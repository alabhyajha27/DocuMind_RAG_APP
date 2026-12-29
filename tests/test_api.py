import uuid

import groq
import httpx
import pytest
from pydantic import SecretStr

from app.exceptions import LLMNotConfiguredError, LLMRateLimitError, LLMTimeoutError
from app.generation.llm_client import GroqClient
from tests.conftest import make_pdf


def upload(client, data=None, name="solar.pdf"):
    data = data or make_pdf("solar panels generate electricity")
    return client.post("/documents/upload", files=[("files", (name, data, "application/pdf"))])


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is False


def test_document_lifecycle(client):
    pdf = make_pdf("solar panels generate electricity")
    created = upload(client, pdf)
    assert created.status_code == 201
    doc_id = created.json()["documents"][0]["document_id"]
    assert upload(client, pdf).status_code == 409
    assert len(client.get("/documents").json()) == 1
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_bad_uploads(client, container):
    assert upload(client, b"nope").status_code == 400
    container.settings.max_upload_mb = 1
    assert upload(client, b"%PDF-" + b"0" * (1024 * 1024 + 1)).status_code == 413


def test_chat_and_debug(client):
    upload(client)
    body = {"question": "solar panels", "session_id": str(uuid.uuid4())}
    reply = client.post("/chat", json=body).json()
    assert reply["sources"][0]["cited"] and reply["sources"][0]["page_number"] == 1
    assert client.get("/retrieval/debug", params={"query": "solar"}).json()[0]["label"] == "S1"
    assert client.delete(f"/chat/{body['session_id']}").status_code == 204
    assert client.post("/chat", json={**body, "question": "  "}).status_code == 422
    assert client.post("/chat", json={**body, "session_id": "x"}).status_code == 422


def test_llm_errors_reach_the_client(client, llm):
    upload(client)
    llm.error = LLMRateLimitError("slow down")
    body = {"question": "solar", "session_id": str(uuid.uuid4())}
    assert client.post("/chat", json=body).status_code == 429


def test_optional_api_key(client, container):
    container.settings.app_api_key = SecretStr("s3cret")
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_groq_client_translates_errors(settings):
    with pytest.raises(LLMNotConfiguredError):
        GroqClient(settings).complete([])

    class Timeout:
        class chat:
            class completions:
                @staticmethod
                def create(**_):
                    raise groq.APITimeoutError(request=httpx.Request("POST", "http://x"))

    with pytest.raises(LLMTimeoutError):
        GroqClient(settings, client=Timeout()).complete([])

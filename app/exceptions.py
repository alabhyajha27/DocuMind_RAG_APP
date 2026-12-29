"""Application errors. Each carries the HTTP status the API should return."""


class DocuMindError(Exception):
    status_code = 500


class InvalidFileError(DocuMindError):
    status_code = 400


class FileTooLargeError(DocuMindError):
    status_code = 413


class UnreadablePDFError(DocuMindError):
    status_code = 422


class DuplicateDocumentError(DocuMindError):
    status_code = 409


class DocumentNotFoundError(DocuMindError):
    status_code = 404


class EmbeddingError(DocuMindError):
    status_code = 500


class LLMError(DocuMindError):
    status_code = 502


class LLMNotConfiguredError(LLMError):
    status_code = 503


class LLMRateLimitError(LLMError):
    status_code = 429


class LLMTimeoutError(LLMError):
    status_code = 504

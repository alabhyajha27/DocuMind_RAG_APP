"""Bundled synthetic corpus and questions (all names and figures are fictional)."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

CORPUS: dict[str, list[str]] = {
    "solar_microgrid.pdf": [
        "The Kestrel Valley microgrid project began in March 2021 to supply reliable electricity to four farming villages. It was led by engineer Priya Raman and funded by the Northfield Rural Trust with a budget of 2.4 million dollars. Before the project, households experienced an average of eleven hours of power cuts per week, mostly during the monsoon season.",
        "The installation consists of 1,200 solar panels with a peak capacity of 480 kilowatts. Energy is stored in lithium iron phosphate batteries rated at 1.1 megawatt hours. This chemistry was chosen over nickel manganese cobalt because it tolerates heat better and has a lower risk of thermal runaway. A diesel generator of 100 kilowatts remains as emergency backup.",
        "Households pay a flat connection fee of 15 dollars and then a tariff of 9 cents per kilowatt hour through prepaid smart meters. Irrigation pumps receive a discounted tariff of 6 cents when they run between ten in the morning and three in the afternoon, when solar output is highest. A village committee of seven members, four of them women, sets tariffs every year.",
        "In its first full year the microgrid reduced weekly power cuts from eleven hours to under one hour and cut diesel consumption by 82 percent. The main operational problem was dust on the panels, which lowered output by up to 14 percent in April. Weekly dry brushing by trained residents solved most of the loss. Expansion to two more villages is planned.",
    ],
    "coral_restoration.pdf": [
        "The Lumen Reef restoration programme started in 2019 after a marine heatwave bleached 63 percent of the coral cover in the lagoon. Marine biologist Daniel Okoro directs the programme from a field station on Tern Island. Its goal is to restore twelve hectares of reef within ten years.",
        "Divers collect broken fragments of branching coral and grow them in underwater nurseries shaped like trees made of fibreglass. After nine months the fragments reach about ten centimetres and are attached to the reef with a marine cement. The team favours genotypes that survived the 2019 heatwave, because they are more likely to tolerate warm water.",
        "Monitoring shows that 74 percent of outplanted corals were alive after two years. The highest losses occurred at sites with poor water flow and near the river mouth, where sediment smothers young coral. Crown of thorns starfish were removed by hand during monthly surveys. Fish abundance on restored plots rose by 40 percent.",
        "The programme costs about 310,000 dollars a year, paid by a tourism levy and grants from the Marlowe Foundation. Local fishers agreed to a no-take zone covering the restored plots. Scientists caution that restoration cannot succeed without cutting global emissions, since repeated heatwaves would bleach the new colonies.",
    ],
    "night_shift_study.pdf": [
        "The Halden Night Shift Study examined how rotating night work affects nurses. Researchers led by Dr. Sofia Lindqvist followed 212 nurses at three hospitals for eighteen months. Participants wore wrist activity monitors and completed a reaction time test at the start and end of each shift.",
        "Nurses on rotating nights slept an average of 5.1 hours per day, compared with 6.9 hours for day staff. Reaction times at the end of a night shift were 18 percent slower than at the start. Self-reported medication errors were most frequent between three and five in the morning.",
        "The team tested two interventions. A planned nap of twenty-five minutes near three in the morning reduced reaction time slowing from 18 percent to 7 percent. Bright light boxes at nursing stations improved alertness but disturbed daytime sleep when used during the last two hours of a shift.",
        "The authors recommend protected nap breaks, forward rotating schedules that move from days to evenings to nights, and no more than three consecutive night shifts. Limitations include reliance on self-reported errors, a sample drawn from one region, and the fact that participants knew they were being monitored.",
    ],
}

SOLAR, CORAL, SLEEP = CORPUS


@dataclass(frozen=True)
class Question:
    question: str
    category: str  # single | multi_passage | multi_document | unanswerable
    relevant: tuple[tuple[str, int], ...] = ()  # (filename, page); independent of chunking
    reference: str = "NOT ANSWERABLE"
    keywords: tuple[str, ...] = field(default_factory=tuple)


def _q(question, category, doc, pages, reference, *keywords):
    return Question(question, category, tuple((doc, p) for p in pages), reference, keywords)


def _multi(question, relevant, reference, *keywords):
    return Question(question, "multi_document", tuple(relevant), reference, keywords)


def _no(question):
    return Question(question, "unanswerable")


DATASET: list[Question] = [
    _q("Who led the Kestrel Valley microgrid project?", "single", SOLAR, [1], "Priya Raman", "Priya Raman"),
    _q("What was the microgrid's budget?", "single", SOLAR, [1], "2.4 million dollars", "2.4 million"),
    _q("What is the peak capacity of the solar installation?", "single", SOLAR, [2], "480 kilowatts", "480"),
    _q("Why were lithium iron phosphate batteries chosen?", "single", SOLAR, [2], "Better heat tolerance and lower thermal runaway risk", "heat", "thermal runaway"),
    _q("What tariff do households pay per kilowatt hour?", "single", SOLAR, [3], "9 cents", "9 cents"),
    _q("When do irrigation pumps get a discount?", "single", SOLAR, [3], "Between 10 am and 3 pm", "ten", "three"),
    _q("What caused panel output to drop in April?", "single", SOLAR, [4], "Dust on the panels", "dust"),
    _q("Who directs the Lumen Reef programme?", "single", CORAL, [1], "Daniel Okoro", "Okoro"),
    _q("How much coral cover was bleached by the heatwave?", "single", CORAL, [1], "63 percent", "63"),
    _q("How are coral fragments grown before outplanting?", "single", CORAL, [2], "In fibreglass tree nurseries underwater", "nurser"),
    _q("What share of outplanted corals survived two years?", "single", CORAL, [3], "74 percent", "74"),
    _q("How is the reef programme funded?", "single", CORAL, [4], "Tourism levy and Marlowe Foundation grants", "levy", "Marlowe"),
    _q("How many nurses took part in the Halden study?", "single", SLEEP, [1], "212", "212"),
    _q("How much did rotating night nurses sleep per day?", "single", SLEEP, [2], "5.1 hours", "5.1"),
    _q("When were medication errors most frequent?", "single", SLEEP, [2], "Between 3 and 5 am", "three", "five"),
    _q("What side effect did bright light boxes have?", "single", SLEEP, [3], "They disturbed daytime sleep", "sleep"),
    _q("How many consecutive night shifts do the authors advise at most?", "single", SLEEP, [4], "Three", "three"),
    _q("How did power cuts change from before the microgrid to its first year?", "multi_passage", SOLAR, [1, 4], "From eleven hours a week to under one", "eleven", "one hour"),
    _q("What backup and storage does the microgrid have, and how much diesel did it save?", "multi_passage", SOLAR, [2, 4], "1.1 MWh batteries, 100 kW diesel backup, 82 percent less diesel", "82", "100"),
    _q("What damaged the coral originally, and what could threaten the new colonies?", "multi_passage", CORAL, [1, 4], "Marine heatwaves", "heatwave"),
    _q("Why are some genotypes preferred, and where were losses highest?", "multi_passage", CORAL, [2, 3], "Heat survivors; poor flow and river mouth sites", "heat", "river"),
    _q("How did night work affect reaction time, and what reduced the effect?", "multi_passage", SLEEP, [2, 3], "18 percent slower; a 25 minute nap cut it to 7", "18", "nap"),
    _q("How were nurses measured, and what limits those measurements?", "multi_passage", SLEEP, [1, 4], "Wrist monitors and reaction tests; self-report and awareness of monitoring", "wrist", "self-report"),
    _multi("Who leads each of the three projects or studies?", [(SOLAR, 1), (CORAL, 1), (SLEEP, 1)], "Raman, Okoro, Lindqvist", "Raman", "Okoro", "Lindqvist"),
    _multi("Which funders paid for the microgrid and the reef work?", [(SOLAR, 1), (CORAL, 4)], "Northfield Rural Trust; tourism levy and Marlowe Foundation", "Northfield", "Marlowe"),
    _multi("Compare the roles of residents in cleaning panels and fishers in protecting the reef.", [(SOLAR, 4), (CORAL, 4)], "Residents brush panels; fishers agreed a no-take zone", "brush", "no-take"),
    _multi("How did heat influence decisions about batteries and coral genotypes?", [(SOLAR, 2), (CORAL, 2)], "Heat tolerance guided both choices", "heat"),
    _multi("What percentage improvements were reported for diesel use and fish abundance?", [(SOLAR, 4), (CORAL, 3)], "Diesel down 82 percent; fish up 40 percent", "82", "40"),
    _no("What is the capital of Australia?"),
    _no("What brand of solar inverter does the microgrid use?"),
    _no("How many corals were planted in 2023?"),
    _no("What was the nurses' average salary?"),
    _no("Who manufactured the wrist activity monitors?"),
    _no("How deep are the underwater coral nurseries?"),
]


def write_corpus(directory: Path) -> list[Path]:
    """Render the bundled corpus as real PDFs."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, pages in CORPUS.items():
        with pymupdf.open() as pdf:
            for text in pages:
                page = pdf.new_page()
                page.insert_textbox(pymupdf.Rect(60, 60, 535, 780), text, fontsize=12)
            paths.append(directory / name)
            pdf.save(paths[-1])
    return paths


def load_dataset(path: Path) -> list[Question]:
    """Load a custom JSON list with the same fields as `Question`."""
    return [
        Question(
            item["question"], item.get("category", "single"),
            tuple((d, int(p)) for d, p in item.get("relevant", [])),
            item.get("reference", "NOT ANSWERABLE"), tuple(item.get("keywords", [])),
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]

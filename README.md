# llm-systematic-review-screening

[![tests](https://github.com/Andrea-Perri/llm-systematic-review-screening/actions/workflows/tests.yml/badge.svg)](https://github.com/Andrea-Perri/llm-systematic-review-screening/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Title/abstract pre-screening for systematic reviews. Three local LLMs vote on each record and,
when they disagree, vote again after reading each other's reasons, as in a Delphi. The output is
a de-duplicated RIS file for the human reviewers, a log of every vote and the numbers for the
PRISMA flow diagram.

The models run on your own machine through [Ollama](https://ollama.com), so the records stay
there and there is nothing to pay per token. Seed and temperature are fixed, so a run can be
repeated.

It does not replace the reviewers. It only removes records that all three models judge out of
scope; everything else goes to human screening, and each removal can be traced and undone.

## Pipeline

```mermaid
flowchart TD
    A[RIS exports<br/>Scopus, Web of Science] --> C
    B[MEDLINE exports<br/>PubMed] --> C
    C[Parse and de-duplicate<br/>DOI, PMID, composite score] --> D{Proximity filter<br/>optional}
    D --> R1[Round 1<br/>3 models x eligibility criteria]
    R1 -->|3/3 KEEP| K[Kept]
    R1 -->|3/3 REMOVE| X[Removed]
    R1 -->|split| R2[Round 2<br/>each model sees round-1 votes and reasons]
    R2 -->|unanimous| K & X
    R2 -->|split| R3[Round 3<br/>full vote history, final attempt]
    R3 -->|unanimous| K & X
    R3 -->|still split| X
    K --> R4[Round 4: precision<br/>stricter criteria, removal only if 3/3]
    R4 --> H[to_screen.ris<br/>human screening in Rayyan / Covidence]
    R4 -->|3/3 REMOVE| X
```

| Step | Detail |
|---|---|
| Parsing | RIS and MEDLINE (.txt / .nbib), format auto-detected; DOI, PMID and ISSN kept for de-duplication |
| De-duplication | Internal duplicates within a database; exact DOI and PMID across databases; then a composite score (title 35, abstract 25, first author 15, year 15, ISSN 10) with a threshold of 75. Merged records keep the most complete metadata. Near misses (60-75) are listed for manual checking |
| Proximity filter | Optional. Reproduces Scopus `W/n` and WoS `NEAR/n` on PubMed or OpenAlex exports, so all databases go through the same search logic |
| Rounds 1-3 | Each criterion gets YES, NO or UNCLEAR. NO needs direct evidence in the abstract; if the information is missing the answer is UNCLEAR. The prompt has few-shot examples and a devil's-advocate check. Records with split votes are screened again with the other models' votes and reasons |
| Round 4 | Stricter criteria on everything kept; removal only if all models agree |
| Failures | JSON output, with regex and per-criterion fallbacks and a short retry prompt. A record the models can't answer on is kept. A checkpoint every 20 votes lets an interrupted run resume |
| Audit | Every vote, reason and raw model answer in `audit_trail.xlsx`; the de-duplication log; PRISMA counts |

The multi-model deliberation follows Akinseloyin, Jiang & Palade, *Biology Methods and
Protocols* 2026 ([doi:10.1093/biomethods/bpag006](https://doi.org/10.1093/biomethods/bpag006)).
The three models come from different families (Qwen, Mistral, Gemma): their errors are less
correlated than those of one family at three sizes.

## Installation

```bash
pip install git+https://github.com/Andrea-Perri/llm-systematic-review-screening

# models (7-9 GB each; they are queried one model at a time, so a 16 GB GPU is enough)
ollama pull qwen3:14b
ollama pull mistral-nemo:12b
ollama pull gemma3:12b
```

Set `OLLAMA_NUM_PARALLEL=4` on the Ollama server (not in Python) to match `workers = 4`.

## Usage

1. Write the protocol: copy [`examples/climate_education.toml`](examples/climate_education.toml)
   and change the topic, the criteria (PICO, PECO, SPIDER or any other letters), the examples and
   the models.
2. Put the database exports in a folder.
3. Run:

```bash
llmscreen my_protocol.toml exports/ -o output/
```

Outputs in `output/`:

| File | Content |
|---|---|
| `to_screen.ris` | Records for human screening |
| `removed.ris` | Removed records, with the round in the note field |
| `screening.csv` | One row per record: decision, round, every vote and reason |
| `audit_trail.xlsx` | Every vote, reason and raw answer, one sheet per round |
| `dedup_log.csv`, `dedup_near_misses.csv` | What was merged and what nearly was |
| `prisma.json` | Numbers for the PRISMA 2020 flow diagram |

In Python each step can also be called on its own:

```python
from llmscreen import read_records, deduplicate, Protocol, OllamaModel, Screener

records, log, near = deduplicate(read_records("exports/"))
protocol = Protocol.from_toml("my_protocol.toml")
models = [OllamaModel("qwen3:14b"), OllamaModel("mistral-nemo:12b"), OllamaModel("gemma3:12b")]
result = Screener(protocol, models).run(records)
```

Any callable `model(system, prompt) -> str` can replace `OllamaModel`, for example a client for
a hosted API if your protocol allows it.

## Reporting

A review that uses the tool should report the models and their versions, the protocol file, the
decision rules above and how many records each round removed (`prisma.json`). Have a person
screen a random sample of `removed.ris` before trusting the removals: what matters is the recall
of the LLM step, and that changes with the topic and the criteria.

## Development

```bash
pip install -e ".[dev]"
pytest          # scripted fake models and a fake Ollama server: no GPU or network needed
```

## Origin

I wrote it for a systematic review of environmental and climate education in European schools
(PNC CLIMA project, CNR-IFT Palermo). The proximity filter was added for the search update of a
meta-analysis on climate-risk perception and pro-environmental behaviour.

## Licence and citation

MIT. If you use the tool, please cite it (`CITATION.cff`) and the multi-LLM collaboration study above.

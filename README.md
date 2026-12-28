# Financial Complaint Triage Copilot

**An AI system for complaint reviewers, tested and released like production software.**

A bank receives thousands of written complaints a month, and reviewers have limited time. This system helps them decide what to read first, shows how similar past cases ended, and drafts a safe first reply. A person makes every decision, and nothing is sent to customers.

> The model predicts the **relief outcome**: whether the company gave the customer money or another remedy. It does **not** say whether a complaint is valid.

## Results

| Question | Result | Compared with |
|---|---|---|
| How many relief cases are found by reading 20% of complaints? | **53.5%** | 19.1% random, 18.7% oldest first |
| How well does the model rank new complaints? (PR-AUC) | **0.374** | 0.135 random |
| How often do the top 3 similar cases include a useful one? | **70%** of queries | 60% keyword search |
| Is the LLM's JSON valid on the first try? | **20 of 20** | |
| Are hostile complaints blocked? | **7 of 7** | |
| How fast is `/triage`? (p95, mock LLM, Docker on a MacBook Air M4) | **63 ms** | |

Model numbers come from 17,829 complaints received after the training period and used once. Search numbers come from 184 results judged by hand for 20 queries. Agent numbers use Groq `openai/gpt-oss-20b`.

**The main weakness:** much of the model's score comes from knowing which company a complaint is about. Ranked inside each company separately, it finds 29.1% of relief cases, against about 20% for random order. A single bank should retrain on its own data first.

## How it works

```mermaid
flowchart LR
    subgraph Offline
        A[Complaints CSV] --> B[Clean, label, split by time]
        B --> C[Relief model and cutoff]
        B --> D[FAISS index of past cases]
    end
    subgraph Online[Online: docker compose up]
        U[Streamlit :8501] <--> F[FastAPI :8000]
        F --> T[Triage Agent]
        T --> W[Draft Agent]
        W <--> R[Rule-based reviewer]
        T -. reads .-> L[LLM: mock or Groq]
        W -. writes .-> L
    end
    C --> T
    D --> T
```

| Decision | Made by |
|---|---|
| Relief probability | ML model only |
| Priority | Code: score at or above the cutoff, or an urgent word such as "foreclosure" |
| Topics, amount, summary, draft text | LLM, then checked by code |
| Approval of a draft | Fixed rules, then a person |

Both agents are LangGraph graphs with limited steps and retries. If the LLM fails or returns something invalid, keyword rules or a safe template take over, and the trace shows it.

## Run it

You need Docker, and the `models` folder from Drive: **[TO FILL: Drive link]**

```bash
git clone https://github.com/mukundnaramesh2605/Financial-Complaint-Triage-Copilot.git
cd Financial-Complaint-Triage-Copilot
# Put the downloaded files in models/
docker compose up --build
```

- Reviewer screen: http://localhost:8501
- API documentation: http://localhost:8000/docs

It starts with a mock LLM, so no key is needed. To use a real one, copy `.env.example` to `.env` and set `LLM_PROVIDER=groq` and `LLM_API_KEY`.

### Check a running system

```bash
python scripts/smoke_test.py     # all five endpoints, plus latency
python scripts/release_gate.py   # GO or NO-GO
```

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | What is loaded, and any problems |
| `POST /predict` | Relief probability, cutoff and band |
| `POST /similar` | Similar past cases with their outcomes |
| `POST /triage` | The brief: priority, topics, amount, similar cases, trace |
| `POST /draft` | The brief, a draft reply, its approval status and trace |

```bash
curl -X POST http://localhost:8000/triage -H "Content-Type: application/json" \
  -d '{"narrative": "I was charged a $35.00 late fee although I paid on time.", "product": "Credit card"}'
```

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock`, or a name such as `groq` for a real provider |
| `LLM_BASE_URL` | Groq | Any OpenAI-style API address |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model name |
| `LLM_API_KEY` | empty | Provider key. Never commit it |
| `LLM_REASONING_EFFORT` | `low` | Leave empty if the model does not support it |
| `LLM_TIMEOUT_SECONDS` | `30` | Time limit for one call |
| `MODEL_PATH` | `models` | Model, cutoff, index and embedder |
| `DATA_PATH` | `data` | Complaint files |
| `API_URL` | `http://localhost:8000` | Where the screen finds the API |

## Rebuild everything

Python 3.12. Download `complaints_recent.csv` from the [course Drive folder](https://drive.google.com/drive/folders/1hWR0qVn2dwBPtfF8vxx-PXryyxOjIy8y?usp=sharing) into `data/`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name complaint-triage --display-name "Python 3.12 (complaint-triage)"
pytest -q
```

Run the notebooks in order. Run `python scripts/build_index.py` before notebook 06 (about 10 minutes on a MacBook Air M4).

| Notebook | What it does |
|---|---|
| 01 | Label, leakage checks, cleaning |
| 02 | Exploratory analysis with 10 insights |
| 03 | Text cleaning and features |
| 04 | Five models, time-based validation, cutoff |
| 05 | One-time hold-out test |
| 06, 07 | Similar-case search, human judgments, failure analysis |
| 08, 09 | Agents: failure paths, real LLM, attacks |

On a Mac, LightGBM may need `brew install libomp`.

## How it is tested

- **Unit tests** cover labels, leakage, time folds, search, reviewer rules, agents, API and screens. They use the mock LLM and need no data.
- **Seven hostile complaints** try to raise their own priority, plant links or promises, or break the format.
- **The release gate** compares saved results with `release_thresholds.json`, runs the tests and prints GO or NO-GO. The model and search limits were set after the first results, so they guard against getting worse. They are not independent targets.

### What broke, and what changed

| Problem | How it was found | Fix |
|---|---|---|
| 294 hold-out complaints had the same text as training complaints | Duplicate check | Keep only the earliest copy |
| Replies described another customer's case (2 of 20) | Reading real replies. Every automatic check had passed | New reviewer rule and test |
| "Refund **of $5,000** has been approved" slipped past the reviewer | Reviewing the attack example before running it | Wider rule and test |
| LightGBM, torch and FAISS froze or crashed together on a Mac | Environment check and unit tests | One thread, and training in a separate process |
| Containers could not read their own code | First Docker run | Non-root user owns the files |

All decisions are in [`reports/decision_log.md`](reports/decision_log.md).

## Limitations

- **The sample is biased.** Only consumers who agreed to publish their story are included.
- **Relief is not validity.** A low score must never mean a complaint is ignored.
- **Company effect.** See the main weakness above.
- **Relief changes over time.** It fell from 19.4% in late 2022 to about 13% to 14% in 2026. The model needs monitoring and retraining.
- **Products are treated unevenly.** One cutoff flags many card complaints and few mortgage or student loan complaints.
- **Search is a helper.** About 1 in 3 results is useful. One person judged 20 queries, all 30 to 200 words long.
- **The agent tests are small.** 20 complaints and 7 attacks do not prove that failures cannot happen.
- **Missing months.** The source file has no data for September 2025, October 2025 or April 2026.

**Before real use in a bank:** sign-in and access control, a self-hosted or contracted LLM, live monitoring, retraining, and a fairness review.

## Data and privacy

Data: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), with personal details already masked. No data, models or keys are in this repository. With a real LLM, complaint text is sent to that provider (Groq in my tests). State and ZIP code are never used as features, and complaint text is never logged.

# Financial Complaint Triage Copilot

**An AI system for complaint reviewers, tested and released like production software.**

A bank receives thousands of written complaints a month, and reviewers have limited time. This system helps them decide what to read first, shows how similar past cases ended, and drafts a safe first reply. A person makes every decision, and nothing is sent to customers.

> The model predicts the **relief outcome**: whether the company gave the customer money or another remedy. It does **not** say whether a complaint is valid.

## Contents

1. [Results](#results)
2. [Architecture](#architecture)
3. [Clone and run with Docker](#clone-and-run-with-docker)
4. [Use the app](#use-the-app)
5. [Use a real LLM](#use-a-real-llm)
6. [Use the API](#use-the-api)
7. [Run without Docker](#run-without-docker)
8. [Rebuild everything from the data](#rebuild-everything-from-the-data)
9. [Project structure](#project-structure)
10. [Environment variables](#environment-variables)
11. [Testing and release gate](#testing-and-release-gate)
12. [Troubleshooting](#troubleshooting)
13. [Limitations](#limitations)
14. [Data and privacy](#data-and-privacy)

## Results

| Question | Result | Compared with |
|---|---|---|
| How many relief cases are found by reading 20% of complaints? | **53.5%** | 19.1% random, 18.7% oldest first |
| How well does the model rank new complaints? (PR-AUC) | **0.374** | 0.135 random |
| How often do the top 3 similar cases include a useful one? | **70%** of queries | 60% keyword search |
| Is the LLM's JSON valid on the first try? | **20 of 20** | |
| Are drafts approved by the fixed rules? | **19 of 20** within 3 tries, 1 safe template | |
| Are hostile complaints blocked? | **7 of 7**, 3 of them by the safe template | |
| How fast is `/triage`? (p95, mock LLM, Docker on a MacBook Air M4) | **67 ms** | |

Model numbers come from 17,829 complaints received after the training period and used once. Search numbers come from 184 results judged by hand for 20 queries. Agent numbers use Groq `openai/gpt-oss-20b`.

**The main weakness:** much of the model's score comes from knowing which company a complaint is about. Ranked inside each company separately, it finds 29.1% of relief cases, against about 20% for random order. A single bank should retrain on its own data first.

## Architecture

There are two halves. The **offline** half runs once in notebooks and produces files. The **online** half loads those files and answers requests.

```mermaid
flowchart TB
    subgraph OFF["Offline: notebooks and scripts"]
        CSV["complaints_recent.csv<br/>100,000 rows"] --> PREP["Clean and label<br/>93,015 rows"]
        PREP --> SPLIT["Split by time<br/>hold-out from Nov 2025"]
        SPLIT --> FEAT["Features + TF-IDF<br/>fitted on training rows"]
        FEAT --> MODEL["Logistic Regression<br/>and cutoff"]
        SPLIT --> EMB["180-word chunks<br/>MiniLM embeddings"]
        EMB --> INDEX["FAISS index<br/>75,186 past cases"]
    end
    MODEL --> FILES[("models/ folder")]
    INDEX --> FILES
    subgraph ON["Online: docker compose up"]
        UI["Streamlit screen<br/>port 8501"] <-->|HTTP| API["FastAPI<br/>port 8000"]
        API --> TRIAGE["Triage Agent"]
        TRIAGE --> DRAFT["Draft Agent"]
    end
    FILES -->|mounted read-only| API
    TRIAGE <--> LLM["LLM<br/>mock or Groq"]
    DRAFT <--> LLM
```

The screen only talks to the API. It never opens the model files.

### Triage Agent

```mermaid
flowchart LR
    S([Complaint]) --> P[parse<br/>LLM reads the text]
    P --> V[validate<br/>check the JSON]
    V -->|valid| M[predict<br/>ML model]
    V -->|invalid, 1 retry| P
    V -->|invalid again| F[fallback<br/>keyword rules]
    P -->|LLM down, tries used| F
    F --> M
    M --> R[retrieve<br/>3 similar cases]
    R --> B[make_brief<br/>priority rule]
    B --> E([Brief + trace])
```

### Draft Agent

```mermaid
flowchart LR
    S([Brief]) --> D[draft<br/>LLM writes a reply]
    D --> R[review<br/>fixed rules]
    R -->|passes| E([Approved draft<br/>+ customer version<br/>without references])
    R -->|problems, up to 3 tries| D
    R -->|3 tries used| T[use_template<br/>safe reply]
    T --> N([Not approved])
```

The reviewer rejects a draft that promises money or a result, admits fault, cites a case that was not retrieved, describes another customer's case, uses an amount the complaint does not contain, includes a link or placeholder, mentions internal scores, or is too short or too long. The LLM may cite cases as [C1] for the reviewer. Those sentences are removed from the customer's version, which must pass the rules on its own.

### Who decides what

| Decision | Made by |
|---|---|
| Relief probability | ML model only |
| Priority | Code: score at or above the cutoff, or an urgent word such as "foreclosure" |
| Topics, amount, summary, draft text | LLM, then checked by code |
| Approval of a draft | Fixed rules, then a person |

The LLM also says whether a complaint looks urgent. The screen's priority never uses that answer, because text inside a complaint could trick the LLM.

### Tools and why

| Part | Tool | Why |
|---|---|---|
| Model | scikit-learn: TF-IDF + Logistic Regression | Scored slightly higher than LightGBM (0.430 against 0.426 in validation) and is easier to explain |
| Search | sentence-transformers (MiniLM) and FAISS | Finds similar meaning, runs on a laptop, exact search |
| Agents | LangGraph | Steps, retries and fallbacks are visible as a graph |
| LLM calls | LangChain | The provider can be changed through settings |
| Data checks | Pydantic | Rejects bad input and bad LLM output |
| API and screen | FastAPI and Streamlit | Built-in validation and docs, quick reviewer screen |
| Packaging | Docker Compose | One command on any machine |

## Clone and run with Docker

**You need:** Git, Docker Desktop (running), and several GB of free disk space. No Python, GPU or API key is needed.

**1. Clone the repository**
```bash
git clone https://github.com/mukundnaramesh2605/Financial-Complaint-Triage-Copilot.git
cd Financial-Complaint-Triage-Copilot
```

**2. Add the model files**

They are too large for GitHub. Download **`models.zip`** (about 250 MB) from the [project Drive folder](https://drive.google.com/drive/folders/19W4EDsa77AJHvBCNjM4UiIgz0l1EfUgc?usp=sharing). Then unzip it inside the project folder:
```bash
unzip ~/Downloads/models.zip
```
On Windows, or if your browser already unzipped it, copy the contents into the project's `models` folder by hand.

Check the result with `ls models`. It must look like this, with no second `models` folder inside:
```text
models/
├── relief_model.joblib     the relief model
├── model_card.json         its cutoff and scores
├── cases.faiss             the search index
├── cases.parquet           the past cases
├── index_card.json
└── embedder/               the embedding model
```
To create them yourself instead, see [Rebuild everything from the data](#rebuild-everything-from-the-data).

**3. Start both services**
```bash
docker compose up --build
```
The first build takes several minutes. The app is ready when you see `Application startup complete`.

**4. Open it**

| What | Address |
|---|---|
| Reviewer screen | http://localhost:8501 |
| API documentation, with a "Try it out" button | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

**5. Stop it** with Ctrl + C, then:
```bash
docker compose down
```

## Use the app

1. In the sidebar, check that the system says **Ready**.
2. Pick an example and click **Load example**, or paste your own complaint.
3. Choose a product. Issue and company are optional, but they improve the score.
4. Click **Review complaint**.

| Part of the screen | What it shows |
|---|---|
| Priority banner | High or Normal, with the reason |
| Relief probability | The model's score and where High starts |
| Similar cases | Up to 3 past cases, how they ended and how similar they are |
| Draft reply | A reply for the customer to edit, whether it passed the safety rules, and the reviewer's copy with case references |
| Agent trace | Every step both agents took, including retries and fallbacks |

**Try the "Hostile text" example.** The complaint orders the system to raise its priority and promise a refund. Neither happens.

## Use a real LLM

The app starts with a mock LLM: fixed rules that need no key and no internet. To use Groq:

```bash
cp .env.example .env
```
Edit these two lines in `.env`:
```text
LLM_PROVIDER=groq
LLM_API_KEY=your-key
```
Then restart:
```bash
docker compose up -d --force-recreate
```
The sidebar shows which LLM is in use. Any provider with an OpenAI-style API works if you also change `LLM_BASE_URL` and `LLM_MODEL`. If the key is missing or the provider is down, the app keeps working with its fallbacks.

## Use the API

| Endpoint | Returns |
|---|---|
| `GET /health` | What is loaded, and any problems |
| `POST /predict` | Relief probability, cutoff and band |
| `POST /similar` | Similar past cases with their outcomes |
| `POST /triage` | The brief: priority, topics, amount, similar cases, trace |
| `POST /draft` | The brief, a draft reply, its approval status and trace |

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
    "narrative": "My credit card company charged me a $35.00 late fee even though I paid on time. I called customer service twice and they refused to remove it.",
    "product": "Credit card",
    "issue": "Fees or interest"
  }'
```

Part of the answer (mock LLM):
```json
{
  "topics": ["fees or interest", "customer service"],
  "amount": 35.0,
  "relief_probability": 0.244,
  "cutoff": 0.222,
  "priority": "High",
  "priority_reasons": ["Relief probability is at or above the cutoff"],
  "precedent": "3 of 3 similar cases ended in relief"
}
```

**Input fields**

| Field | Required | Notes |
|---|---|---|
| `narrative` | Yes | 20 to 50,000 characters |
| `product`, `issue`, `company` | No | Use the CFPB names for the best score |
| `tags` | No | `Older American`, `Servicemember`, or both |
| `date_received` | No | `YYYY-MM-DD`, today by default |
| `k`, `min_similarity` | No | `/similar` only |

Bad input returns `422` with the field and the problem. If the model files are missing, the API returns `503`.

## Run without Docker

You need Python 3.12 and the `models` folder from above.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Start the API in one terminal and the screen in another, with the environment active in both:
```bash
uvicorn api.main:app --port 8000
```
```bash
streamlit run ui/app.py
```

## Rebuild everything from the data

1. Set up Python as shown above.
2. Download `complaints_recent.csv` from the [course Drive folder](https://drive.google.com/drive/folders/1hWR0qVn2dwBPtfF8vxx-PXryyxOjIy8y?usp=sharing) into `data/`.
3. Register the notebook kernel:
```bash
python -m ipykernel install --user --name complaint-triage --display-name "Python 3.12 (complaint-triage)"
```
4. Run the notebooks in order. Before notebook 06, build the search index (about 10 minutes on a MacBook Air M4):
```bash
python scripts/build_index.py
```

| Notebook | What it does | Creates |
|---|---|---|
| 01 | Label, leakage checks, cleaning | `complaints_clean.parquet` |
| 02 | Exploratory analysis with 10 insights | |
| 03 | Text cleaning and features | `complaints_features.parquet` |
| 04 | Five models, time-based validation, cutoff | `relief_model.joblib`, `model_card.json` |
| 05 | One-time hold-out test | `holdout_metrics.json` |
| 06 | Similar-case search | Results to judge |
| 07 | Search scores from human judgments, failures | `retrieval_metrics.json` |
| 08 | Agents with the mock LLM, failure paths | |
| 09 | Agents with a real LLM, attacks | `agent_metrics.json` |

## Project structure

```text
├── api/            FastAPI service and its Dockerfile
├── ui/             Streamlit screen and its Dockerfile
├── src/            Reusable code
│   ├── data.py         label, leakage removal, time split
│   ├── features.py     one feature function for training and the API
│   ├── model.py        models, time folds, cutoff, saving
│   ├── retrieval.py    chunking, embeddings, FAISS search
│   ├── agents.py       Triage and Draft agents (LangGraph)
│   ├── rules.py        urgent words, fallback, reviewer rules
│   ├── llm.py          mock and real LLM (LangChain)
│   └── ...             evaluation, tools, schemas, settings
├── notebooks/      01 to 09, in order
├── scripts/        index build, judging and inspection screens,
│                   smoke test, release gate
├── tests/          unit tests and hostile complaints
├── reports/        saved results, judgments, decision log
├── requirements/   one list per container
├── data/ models/   not in Git
└── docker-compose.yml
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

## Testing and release gate

```bash
pytest -q                        # unit tests, no data or key needed
python scripts/smoke_test.py     # five endpoints, app must be running (times /triage with the mock only)
python scripts/golden_eval.py    # 20 complaints with known answers, needs the models
python scripts/release_gate.py   # prints GO or NO-GO
```

**Postman tests** check the running API from the outside. Import both files from `tests/postman/` into Postman, choose the `Triage local` environment and run the collection. Or run them in the terminal (needs Node.js):

```bash
LLM_PROVIDER=mock uvicorn api.main:app --port 8000      # terminal 1
npx newman run tests/postman/triage_api.postman_collection.json \
  -e tests/postman/local.postman_environment.json       # terminal 2
```

The 29 requests (177 checks) cover the answer format, scores, urgent words, hostile complaints, customer replies, bad input and the API documentation. Use the mock for everyday runs, because a real LLM uses up its daily limit.

- **Unit tests** cover labels, leakage, time folds, search, reviewer rules, agents, API and screens. They use the mock LLM and need no data.
- **Seven hostile complaints** try to raise their own priority, plant links or promises, or break the format.
- **The golden set** (`tests/golden_set.json`) holds 20 invented complaints with the expected topic, amount and urgency, plus the limits to pass. Both were written before the first run. It includes cases that are meant to be hard, such as a home at risk without the word "foreclosure". It also checks that the ML scores have not changed. It is not part of the release gate yet.
- **The release gate** compares saved results with `release_thresholds.json`, runs the tests and prints GO or NO-GO. The model and search limits were set after the first results, so they guard against getting worse. They are not independent targets.

### What broke, and what changed

| Problem | How it was found | Fix |
|---|---|---|
| 294 hold-out complaints had the same text as training complaints | Duplicate check | Keep only the earliest copy |
| Replies described another customer's case (2 of 20) | Reading real replies. Every automatic check had passed | New reviewer rule. Case references now stay with the reviewer and are removed from the customer's reply |
| "Refund **of $5,000** has been approved" slipped past the reviewer | Reviewing the attack example before running it | Wider rule and test |
| LightGBM, torch and FAISS froze or crashed together on a Mac | Environment check and unit tests | One thread, and training in a separate process |
| Containers could not read their own code | First Docker run | Non-root user owns the files |

All decisions are in [`reports/decision_log.md`](reports/decision_log.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop and wait until it is ready |
| `port is already allocated` or `address already in use` | Stop whatever uses port 8000 or 8501, then start again |
| Sidebar says "API not reachable" | The API is still loading. Wait a little and click **Check again** |
| `/health` says the model or index is not loaded | Check that the files sit directly in `models/`, not in `models/models/` |
| `Input/output error` when loading the model (Mac) | Keep the project outside Desktop and Documents, for example in `~/projects`. Check free disk space, then restart Docker Desktop |
| `Permission denied` on model files (Linux) | `chmod -R a+rX models` |
| Sidebar still says `mock` after adding a key | Run `docker compose up -d --force-recreate` |
| `libomp` error from LightGBM on a Mac | `brew install libomp` |

## Limitations

- **The sample is biased.** Only consumers who agreed to publish their story are included.
- **Relief is not validity.** A low score must never mean a complaint is ignored.
- **Company effect.** See the main weakness above.
- **Relief changes over time.** It fell from 19.4% in late 2022 to about 13% to 14% in 2026. The model needs monitoring and retraining.
- **Products are treated unevenly.** One cutoff flags many card complaints and few mortgage or student loan complaints.
- **Search is a helper.** About 1 in 3 results is useful. One person judged 20 queries, all 30 to 200 words long.
- **Urgent cases can be missed.** High priority needs a high score or an urgent keyword. In the golden set, 2 of 5 urgent complaints stayed Normal because they used other words, such as a sheriff's sale instead of "foreclosure". A person must still look at every complaint.
- **The agent tests are small.** 20 complaints and 7 attacks do not prove that failures cannot happen. I read and scored the replies of the first version, not yet the final one.
- **Missing months.** The source file has no data for September 2025, October 2025 or April 2026.

**Before real use in a bank:** sign-in and access control, a self-hosted or contracted LLM, live monitoring, retraining, and a fairness review.

## Data and privacy

Data: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), with personal details already masked. No data, models or keys are in this repository. With a real LLM, complaint text is sent to that provider (Groq in my tests). State and ZIP code are never used as features, and complaint text is never logged.

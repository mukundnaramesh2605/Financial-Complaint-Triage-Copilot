# Decision log

| Date | Decision | Reason | Trade-off or evidence |
|---|---|---|---|
| 2026-12-28 | Build mandatory Steps 1 to 9 first; cut SVM, LSTM, MLflow and drift check | Deadline is 2026-12-30 | Advanced and optional items in the brief |
| 2026-12-28 | Retrieval index holds only cases from before the hold-out | Every evaluation query is newer than every result | The newest cases are not searchable |
| 2026-12-28 | One feature function for training and the API | Prevents training and serving mismatch | None |
| 2026-12-28 | `/draft` runs triage itself | Callers cannot pass in a fake brief or citations | Triage can run twice |
| 2026-12-28 | Agents are plain Python state machines | Every line can be explained and tested | No framework features |
| 2026-12-28 | Mock LLM by default, Groq for the demo | No local model to run; tests work offline | Daily rate limits; public complaint text goes to a third party |
| 2026-12-28 | Python 3.12 everywhere (local venv and Docker) | Already installed on the dev machine; all pinned versions install and pass `check_env.py` | Replaces the earlier 3.11 plan |
| 2026-12-28 | One OpenMP thread when LightGBM, torch and FAISS share a process on a Mac; training and embedding run separately | Their OpenMP libraries deadlocked | `check_env.py` hung before the change and passed after it on macOS 27.3.1 |
| 2026-12-28 | Keep only the earliest copy of a repeated narrative | Stops the model being tested on text it trained on | 294 hold-out rows shared text with training; rows 100,000 to 93,015, relief rate 16.2% to 15.0% |
| 2026-12-28 | Drop `timely_response`, `public_response`, `company_response` and `date_sent` | Filled in after the company handles the case | Relief rate is 3.9% for late responses and 16.5% for timely ones |
| 2026-12-28 | Study EDA patterns on the training period only | Looking at the hold-out would influence feature choices | Only volume and quarterly relief use all dates, to describe drift |
| 2026-12-28 | Keep long narratives and cap the word-count feature at the IQR limit | They are real complaints, not errors | 6.1% of training rows exceed 558 words; relief 14.1% against 15.5% |
| 2026-12-28 | Merge old and new product names before modelling | CFPB renamed products in August 2023 | "Credit card or prepaid card" ends as "Credit card" and "Prepaid card" begin |

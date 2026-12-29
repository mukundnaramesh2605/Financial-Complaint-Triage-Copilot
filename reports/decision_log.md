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
| 2026-12-28 | Split features into a row-by-row function and a fitted preprocessor | The API gets the same features as training, and nothing is learned outside training rows | Unit test compares one row alone with the same row in a table |
| 2026-12-28 | Keep "no", "not", "never" and "nor" in the text | They change the meaning of a complaint | Standard stop-word lists remove them |
| 2026-12-28 | Keep the top 50 companies and group the rest as Other | New companies must not break the API | 2,050 companies fall into Other, covering 35.5% of training complaints |
| 2026-12-28 | Choose the simplest model within 0.01 PR-AUC of the best | A tiny gain is not worth a model that is harder to explain | Rule set before any model was trained |
| 2026-12-28 | No class weights or SMOTE | Scores stay close to real probabilities; the capacity cutoff handles the imbalance | Rejected: weights would inflate the probability shown to reviewers |
| 2026-12-28 | Final model: Logistic Regression with all features | Best PR-AUC in cross-validation, simpler and faster than LightGBM | CV PR-AUC 0.430 against 0.426 for LightGBM; random ranking 0.134 |
| 2026-12-28 | Save the cutoff at 0.2219, not 0.5 | 20 percent of the latest validation block scores at or above it | Only 5.1% would score at or above 0.5 |
| 2026-12-28 | Also test ranking inside each company | Top model signals are company names, some of them inside the text, and a real bank sees only its own complaints | Added to notebook 05 before running the hold-out |
| 2026-12-28 | Freeze the model after the hold-out test | Tuning on the hold-out would make the result dishonest | Hold-out PR-AUC 0.374 against 0.135 random; recall in top 20% is 53.5%, but 29.1% when ranking inside each company |
| 2026-12-28 | Bring back the TF-IDF versus embeddings comparison | With one system, Recall@5 against its own judged pool is always 100% and says nothing | Ahead of schedule on day 1; replaces the earlier cut |
| 2026-12-28 | Judge results blind | Hiding the system, score and outcome keeps the judgments fair | Judging app shows only the two texts |
| 2026-12-28 | Judge 20 queries instead of 30 | Deadline; the queries stay spread over all 9 product groups | 184 pairs judged by one person, 57 relevant; stated as a limitation |
| 2026-12-28 | The LLM's "urgent" answer does not affect priority | Text inside a complaint could trick the LLM into raising its own priority | Priority uses only the model cutoff and a fixed list of urgent words |
| 2026-12-28 | Reject any dollar amount the complaint does not contain | Stops made-up amounts in the brief and the reply | Checked in both the extraction validator and the draft reviewer |
| 2026-12-28 | Keep the minimum similarity at 0.50 | It blocks unrelated text; within judged results, similarity barely separates good from bad cases | Precision is 35.0% at 0.50 and 38.7% at 0.70, where 6 of 35 relevant cases are lost |
| 2026-12-28 | Keep embeddings as the main search | Better at rank 3 and 5, and cases are shown as a list of 3 | Precision@3 0.367 against 0.283; keyword search is better at rank 1 (0.450 against 0.250); only 20 queries |
| 2026-12-28 | Serve without LightGBM | The final model does not need it, and it crashed next to FAISS on a Mac | A unit test checks that the API path never imports it |
| 2026-12-28 | Containers run as a non-root user that owns the code | Safer than root | The first build failed with "Permission denied" on private files; fixed with `COPY --chown` |
| 2026-12-28 | Release thresholds are written in `release_thresholds.json` | The GO or NO-GO rule is visible and versioned | Model and search limits were set after seeing the first results, so they protect against regressions; they are not independent targets |
| 2026-12-28 | Moved both agents to LangGraph, and LLM calls to LangChain (replaces the plain Python agents) | Standard tools that other engineers know; retry and fallback paths are visible as a graph | Old and new agents gave identical results in 3,072 combinations of good, broken and failed LLM replies; costs three more dependencies |
| 2026-12-28 | LangSmith tracing is switched off in code | It would send complaint text to another company | Our own trace is returned by the API |
| 2026-12-28 | The release gate ignores agent results from the mock LLM | The mock always behaves, so its scores prove nothing about quality | Covered by a unit test |
| 2026-12-28 | New reviewer rule: a reply must not describe another customer's case | Found by reading 20 real replies; the automatic checks had approved all of them | 2 of 20 replies did this, for example "[C1], where a resolution was provided"; section 1 scores in notebook 09 are from before the fix |
| 2026-12-28 | Tested the README from a clean clone, with models downloaded from Drive | An evaluator will start the same way | `/health` returned ok with 75,186 cases. The first try failed with "Input/output error"; it worked after moving the clone to `~/projects` and restarting Docker, so the exact cause is not proven |
| 2026-12-28 | Case references are shown to the reviewer only and removed from the customer's reply | The first fix blocked some wordings but still let replies mention another case | Applied to the 20 saved Groq replies, all stay valid without the reference sentence; notebook 09 section 7 tests the final version again |
| 2026-12-29 | Postman tests for the running API, next to the pytest suite | pytest checks the code from the inside; Postman checks the real server the way a caller sees it | Four bugs were planted on purpose (case leak, changed score, missing urgent rule, extra fields accepted) and the collection caught all four |
| 2026-12-29 | The API documentation is tested, not only generated | The `/docs` page showed the wrong 422 format, no 503 and no usable example | pytest and Postman now compare the documentation with the real answers. Broken JSON also reported a character position as the field; it now says `body` |
| 2026-12-29 | Golden set of 20 invented complaints with expected answers and limits | The earlier agent tests checked format and safety, not whether topic, amount and urgency were right | Labels and limits were written before any run on the real model. Invented text can be committed. The set must not be used for tuning and then quoted as proof |

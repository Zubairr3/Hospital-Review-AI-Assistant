# Interview Guide: Hospital Review Intelligence

## 30-second project pitch

“Hospital Review Intelligence helps operations teams explore unstructured patient feedback. It retrieves relevant reviews with TF-IDF and cosine similarity, optionally uses Gemini through LangChain to summarize only those retrieved records, and shows review IDs and source text so users can verify the answer. It also offers hospital-filtered topic counts and exploratory sentiment labels. The emphasis is evidence and transparency: weak matches abstain, and the sentiment labels are documented as heuristics rather than validated predictions.”

## What the project does

The repository contains a CSV dataset, a Python retrieval-and-analysis module (`Rag_Char.py`), a Gradio front end (`app.py`), tests (`test_app.py`), and GitHub Actions CI. A user can ask a question such as “What do patients say about wait times?” or filter to one hospital. The assistant searches review text, displays relevant evidence, and—if configured—asks Gemini to synthesize that evidence. The topic overview groups reviews by a short list of operational aspects.

It is an analytics/portfolio demo, **not** a medical product. It does not diagnose, recommend treatment, establish causation, or guarantee that the source reviews are representative.

## Walkthrough of the pipeline

1. **Load and validate data.** `HospitalReviewBot` reads `reviews.csv`, checks for the required `review` column, and retains only review ID, review text, and hospital name. Patient and physician name columns are deliberately excluded from the model context.
2. **Index text.** `TfidfVectorizer` converts each review to a sparse vector. TF-IDF gives more weight to words that distinguish one review from the collection and less weight to words appearing everywhere.
3. **Retrieve evidence.** The question is transformed with the same vectorizer. Cosine similarity ranks reviews by direction similarity between query and review vectors. A minimum relevance threshold filters out weak matches; an optional hospital selection restricts candidates.
4. **Generate an answer (optional).** With `GOOGLE_API_KEY`, LangChain composes a prompt containing only retrieved evidence and calls Gemini. The prompt requests concise, grounded summaries and citations by review ID. No key means retrieval remains usable and the app clearly says that generated synthesis is unavailable.
5. **Display inspectable results.** Gradio displays the answer and review IDs, text, and similarity scores so a user can inspect the supporting source. A separate view counts reviews mentioning selected aspects.
6. **Summarize topics cautiously.** Aspect categories use keyword lists. The sentiment label compares appearances of small positive and negative word lists. This is a transparent prototype heuristic, not a robust sentiment model and not a statistically validated result.

## Why TF-IDF instead of a vector database?

The dataset is a static local CSV and is small enough for an in-memory sparse matrix. TF-IDF is lightweight, fast to build, inexpensive, and easy to explain. This tradeoff avoids extra database infrastructure. It is lexical matching, however: semantically similar wording with few shared terms may be missed. A future enhancement would benchmark embeddings or hybrid retrieval against a labeled question-to-review evaluation set before replacing the baseline.

## Important design decisions

- **Evidence is visible:** citations and retrieved text make outputs auditable; a fluent summary alone is insufficient.
- **Abstention matters:** a low similarity score should not be treated as relevant evidence. The current threshold is a simple initial guard and should be calibrated on representative queries.
- **No date-based trend charts:** the dataset has no review date, so temporal analysis would be unsupported.
- **No claims of “secure database”:** the app currently reads a local CSV. Real deployment requires an explicit data-protection design.
- **No clinical conclusions:** feedback is subjective and may be incomplete or biased; summaries are operational exploration only.

## How to explain testing

The pytest suite checks that (1) a query retrieves a matching review and hospital filtering is applied, (2) unrelated queries are rejected, (3) aspect counts and example IDs are correct, (4) a missing API key leaves evidence retrieval available without pretending a summary was generated, and (5) missing or malformed CSVs produce clear states. Tests do not call the external Gemini service.

## Likely interview questions

### What makes this RAG?

The system first retrieves a small set of records from a source collection, then supplies those records as context to a generative model to answer the user's question. The retrieval step grounds generation in the review corpus. It is a small, local RAG implementation rather than a vector-database-backed service.

### What does TF-IDF do?

It represents text as weighted term features. A word gets higher weight when it is important to a document but not common across all documents. This provides a sparse representation that can be compared using cosine similarity.

### What are the limitations?

Lexical retrieval can miss paraphrases; a fixed top-k and threshold may not generalize; reviews can be biased or contain sensitive text; LLMs can still misstate evidence; and the keyword sentiment heuristic is crude. There is not yet a labeled benchmark or a statistically validated sentiment classifier.

### How would you improve quality?

Create a de-identified evaluation set of realistic questions with relevant review IDs. Measure retrieval precision/recall or recall@k, then compare TF-IDF, embeddings, and hybrid retrieval. Evaluate answer claims against cited evidence, calibrate abstention, and test across hospitals and topics. Only promote changes that improve measured results.

### How would you make it production-ready?

Use an approved, de-identified data source; define access, retention, and audit policies; remove or redact identifiers in review text; use secrets management; add authentication and rate limits; monitor model latency, cost, and failures; version datasets and prompts; and run privacy and quality evaluations. Keep humans responsible for operational decisions.

### Why does sentiment say “heuristic”?

The current labels come from small transparent positive/negative keyword lists. They can miss negation (“not clean”), context, sarcasm, and mixed sentiment. Calling them model predictions would overstate validity; they are exploratory indicators until assessed against labeled data.

## Resume phrasing

Use only claims you have verified and can explain. For example:

> Built a Gradio-based patient-feedback analysis prototype using TF-IDF/cosine-similarity retrieval and optional Gemini RAG; added source-review citations, hospital filtering, low-confidence abstention, aspect summaries, and automated tests.

Do not report accuracy, impact, or dataset scale without measuring and documenting it.

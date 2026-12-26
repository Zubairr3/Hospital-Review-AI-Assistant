# Hospital Review Intelligence

An evidence-first RAG portfolio application for exploring patient feedback. Ask a question, optionally filter to a hospital, and receive a concise Gemini summary alongside the retrieved review IDs and source text. A topic overview shows exploratory counts and rule-based sentiment for common operational areas.

> **Scope:** This is a portfolio demonstration for analyzing review text. It is not a clinical decision-support system, does not provide medical advice, and its keyword sentiment labels are not validated.

## Features

- **Evidence-grounded chat:** TF-IDF and cosine similarity find relevant reviews. The answer displays review IDs, text, and retrieval scores so users can inspect the source.
- **Abstention on weak matches:** Queries below a small similarity threshold do not get sent to Gemini as if relevant.
- **Hospital filter:** Restrict both retrieval and topic overview to one hospital.
- **Topic overview:** Counts reviews mentioning wait times, communication, staff/care, cleanliness/facilities, and billing; shows an explicitly heuristic sentiment label and example IDs.
- **Graceful no-key mode:** Retrieval, evidence, and topic insights work without `GOOGLE_API_KEY`; generated summaries are disabled and the UI says so.
- **Privacy-conscious context:** The CSV's patient and physician name columns are not included in model context or shown in the UI. Review text itself may still contain identifying details; use appropriately authorized, de-identified data.

## Architecture

```text
reviews.csv
   │ CSV reader (review text, review ID, hospital only)
   ├── TF-IDF vectorization → cosine-similarity retrieval → relevance threshold
   │                                                        ├── evidence citations
   │                                                        └── Gemini + LangChain summary
   └── keyword aspect matching → exploratory counts/sentiment
                                      │
                               Gradio interface
```

Retrieval is lexical, not embedding-based semantic search. It is intentionally lightweight and in-memory for a static CSV. The topic sentiment classifier counts a small set of positive/negative words and is not a trained or validated model; mixed results are possible. The CSV has no date field, so this application does not claim to analyze trends over time.

## Run locally

1. Install Python 3.10 or newer and dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. For generated summaries, configure a Google Gemini API key:

   ```bash
   export GOOGLE_API_KEY="your-api-key"  # PowerShell: $env:GOOGLE_API_KEY="your-api-key"
   ```

   Without a key, the app still provides retrieval evidence and topic insights.

3. Start the web app from the repository root:

   ```bash
   python app.py
   ```

   Keeping the working directory at the repository root ensures `reviews.csv` is found.

## Tests

```bash
pip install pytest
pytest -q
```

Tests exercise relevant evidence retrieval, hospital filtering, low-relevance abstention, topic counts, no-key behavior, and invalid/missing data. They do not make live Gemini requests.

## Data format

`reviews.csv` must contain a `review` column. Optional columns are `review_id` and `hospital_name`; if IDs are absent, row numbers are used. Other columns are ignored. Do not commit real identifiable patient data or secrets. If using real feedback, follow applicable consent, privacy, retention, and access-control requirements before deployment.

## Interview-ready summary

> “I built a review-analysis assistant using a lightweight RAG pipeline. It loads reviews from CSV, retrieves relevant records with TF-IDF and cosine similarity, and optionally uses Gemini through LangChain to synthesize a short answer. Each response includes the evidence IDs and excerpts, and low-relevance queries abstain. I also added hospital filtering and exploratory topic-level summaries. The sentiment is deliberately described as a keyword heuristic rather than a validated model. The interface runs in Gradio, and tests cover retrieval, filtering, missing configuration, and data errors.”

For the longer explanation and likely interview questions, see [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md).

## Deployment

The app can be deployed on Hugging Face Spaces or another Python host. Configure `GOOGLE_API_KEY` in the host's secret settings if summaries are desired; do not put API keys in source code. Verify the deployment's Python version, installed dependencies, dataset access, and data-handling policy before sharing it.

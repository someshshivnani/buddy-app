# Buddy App MVP

This project is a starter implementation for a productivity buddy with four experience areas:

1. Knowledge Navigator
2. MOM / mail-based report generator
3. HR policy chatbot
4. New joiner buddy

## What is included

- A simple web UI with tabs for each feature.
- Demo-backed responses for knowledge search, MOM generation, HR policy lookup, and onboarding guidance.
- Integration hooks for Confluence and Gmail so you can replace the demo data with real connectors later.

## Run locally

```bash
cd /Users/shashikantborgavakar/projects/buddy-app
python3 app/server.py
```

Then open http://127.0.0.1:8000.

## Real integration plan

- Confluence: configure `CONFLUENCE_BASE_URL`, `CONFLUENCE_USERNAME`, and `CONFLUENCE_API_TOKEN` in `.env` and replace the demo search logic in `app/server.py`.
- Gmail: configure `GMAIL_CREDENTIALS_PATH` and `GMAIL_USER_ID` and replace the sample mail data with a real mailbox fetcher.
- Vertex AI / vector DB: wire the retrieved Confluence pages into an embeddings index for semantic search.

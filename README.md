# Sino Pulse

Sino Pulse is a Streamlit-based public opinion analysis system for tracking social discussion around events, collecting multi-platform content, running structured political analysis, and generating reports.

## What is included in this public repo

- `app.py`: Streamlit application entrypoint
- `sinopulse/`: core pipeline, models, engines, and utilities
- `scripts/`: helper scripts for data prep and evaluation
- `tests/`: regression and engine-level tests
- `.env.example`: environment variable template

## What is intentionally excluded

- local secrets in `.env`
- browser session data and crawler runtime state
- generated databases, reports, exports, and logs
- local knowledge-base artifacts and raw data dumps

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Project structure

```text
sinopulse/
  engines/         Core analysis engines
  llm/             LLM client and model routing
  models/          SQLAlchemy models and schema
  orchestrator/    End-to-end pipeline orchestration
  utils/           Shared utilities
tests/             Automated tests
scripts/           Supporting scripts
```

## Notes

This repository is a cleaned public snapshot of the core application code. Local datasets, outputs, and machine-specific runtime files are intentionally not versioned.

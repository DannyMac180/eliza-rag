# Eliza SEC Filing RAG Demo

## Prerequisites

- Python 3.11 or newer
- An `OPENAI_API_KEY` for the final synthesis call

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Optional:

```bash
cp .env.example .env
```

## Build The Index

The build script downloads the SEC corpus automatically if it is not already present.

```bash
source .venv/bin/activate
python scripts/build_index.py
```

## Run The App

```bash
source .venv/bin/activate
streamlit run app.py
```

Then open the local URL printed by Streamlit, usually [http://localhost:8501](http://localhost:8501).

## Environment Variables

- `OPENAI_API_KEY`: required for the final answer generation call
- `OPENAI_MODEL`: optional, defaults to `gpt-4.1-mini`
- `OPENAI_BASE_URL`: optional, for an OpenAI-compatible endpoint

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python scripts/build_index.py
streamlit run app.py
```

## Troubleshooting

- If `python scripts/build_index.py` says a dependency is missing, activate `.venv` and run `pip install -e '.[dev]'`.
- If the app starts but does not generate a final answer, check that `OPENAI_API_KEY` is set and valid.

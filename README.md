# CDC PLACES Chat

A local RAG (Retrieval-Augmented Generation) system for querying CDC PLACES community health data using natural language. Ask questions about health metrics across US census tracts and get AI-powered answers backed by real data.

## What it does

- Chat with ~83,500 US census tracts worth of CDC health data
- Query 40 health measures (chronic conditions, risk behaviors, preventive care, disabilities, social determinants of health)
- Get statistics by state, county, or individual census tract
- Explore correlations between health measures
- Everything runs locally — no cloud APIs required

## Prerequisites

- **Python 3.14+** with [uv](https://docs.astral.sh/uv/)
- **Docker** (for PostgreSQL + pgvector)
- **[Ollama](https://ollama.com/)** with two models pulled:
  ```bash
  ollama pull nomic-embed-text   # embeddings
  ollama pull qwen3.5            # chat
  ```

## Data

Download the CDC PLACES Census Tract Data CSV from the [CDC PLACES website](https://www.cdc.gov/places/index.html) (2025 release) and place it in the `data/` directory. The file should match the pattern `PLACES__Census_Tract_Data_*.csv`.

The data dictionary (`data/CDC_places_data_dictionary.csv`) is already included in this repo.

## Setup

**1. Install dependencies**
```bash
uv sync --all-extras
```

**2. Start the database**
```bash
docker compose up -d
```

**3. Ingest the data** (takes a few minutes — loads 83K tracts + generates embeddings)
```bash
uv run python -m src.ingest
```

**4. Start chatting**
```bash
uv run python -m src.agent
```

Or use the installed scripts:
```bash
uv run cdc-ingest   # ingest data
uv run cdc-chat     # start chat
```

## Example questions

```
> What is the diabetes rate in Kings County, New York?
> How does obesity correlate with physical inactivity in Texas?
> Which census tracts in Cook County have the highest food insecurity?
> Compare mental health distress between Brooklyn and Manhattan
> What are the SDOH indicators for Los Angeles County?
```

## Architecture

```
src/
  database.py   — SQLAlchemy ORM models (TractHealthData, MeasureMetadata)
  ingest.py     — ETL pipeline: CSV → PostgreSQL + Ollama embeddings
  agent.py      — Pydantic-AI agent with three tools

semantic_model.yml  — Measure definitions + AI context (synonyms, descriptions)
docker-compose.yml  — PostgreSQL 17 + pgvector
```

**Agent tools:**
- `search_measures` — semantic search over measure embeddings to find relevant CDC codes
- `get_location_stats` — mean/min/max prevalence for measures filtered by location
- `calculate_correlation` — Pearson correlation between two measures across tracts

**Database:** PostgreSQL 17 with pgvector. Credentials: `cdc_user` / `cdc_password`, database `cdc_places`, port `5432`.

**Models:** `qwen3.5` for chat, `nomic-embed-text` for 768-dim embeddings, both served via local Ollama.

## Health measures

40 measures across six categories:

| Category | Examples |
|---|---|
| Chronic conditions | Diabetes, obesity, hypertension, heart disease, COPD, asthma |
| Risk behaviors | Smoking, binge drinking, physical inactivity, short sleep |
| Preventive services | Checkups, mammography, colonoscopy, dental visits |
| General health | Fair/poor health, mental distress, physical distress |
| Disabilities | Hearing, vision, mobility, cognitive, self-care |
| Social determinants (SDOH) | Food insecurity, housing insecurity, lack of transportation, loneliness |

## Testing

```bash
# Unit tests only (no Docker required)
uv run pytest tests/ -v -m "not integration"

# All tests including integration (Docker must be running)
uv run pytest tests/ -v
```

Integration tests use [testcontainers](https://testcontainers.com/) to spin up a real pgvector instance automatically.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Dependencies
uv sync --all-extras

# Run all tests
uv run pytest tests/ -v

# Run only unit tests (no Docker required)
uv run pytest tests/ -v -m "not integration"

# Run a single test
uv run pytest tests/test_ingest.py::TestGeolocationParsing::test_valid_point -v

# Infrastructure
docker compose up -d          # Start PostgreSQL + pgvector
docker compose down            # Stop

# Data ingestion (requires Docker DB + Ollama with nomic-embed-text)
uv run python -m src.ingest

# Interactive chat (requires Docker DB + Ollama with qwen3.5 + nomic-embed-text)
uv run python -m src.agent
```

## Architecture

This is a local RAG system for querying CDC PLACES community health data. Users ask natural language questions about health metrics by census tract, and a pydantic-ai agent queries structured PostgreSQL data.

**`src/database.py`** — ORM models and DB setup. Two tables:
- `TractHealthData`: Wide table, one row per census tract (83,522 rows), with 40 health measure columns generated programmatically from the `MEASURES` list. Each measure has `_crude_prev` (Float) and `_crude_95ci` (String) columns.
- `MeasureMetadata`: One row per CDC measure (40 rows) with a `Vector(768)` embedding column for semantic search via pgvector.
- `MEASURES` is the single source of truth for all 40 CDC measure IDs — used by both models and the ingestion pipeline.

**`src/ingest.py`** — ETL pipeline that reads CSV with Polars, bulk-inserts tract data in 5K-row chunks, generates embeddings via Ollama REST API (`nomic-embed-text`), and loads measure metadata.

**`src/agent.py`** — Pydantic-ai agent with three tools:
- `search_measures`: pgvector cosine similarity search on measure embeddings to find relevant CDC measure codes from natural language.
- `get_location_stats`: Queries `TractHealthData` for specific measures filtered by location, returns mean/min/max across tracts.
- `calculate_correlation`: Pearson correlation between two measures across tracts in a location.
- Agent uses `OpenAIChatModel` with `OllamaProvider` pointing at local Ollama (`qwen3.5`).
- System prompt is built dynamically from `semantic_model.yml` ai_context fields.

**`semantic_model.yml`** — OSI (Open Semantic Interchange) v0.1.1 semantic layer. Defines all 40 measures with `ai_context` (synonyms, plain-English descriptions) that the agent uses for prompt construction and tool output enrichment. Single source of truth for how measures should be interpreted by AI.

**`docker-compose.yml`** — PostgreSQL 17 with pgvector extension (`pgvector/pgvector:pg17`). Credentials: `cdc_user`/`cdc_password`, database: `cdc_places`, port 5432.

## Testing

Integration tests (marked `@pytest.mark.integration`) use **testcontainers** to spin up a real pgvector PostgreSQL container. Docker must be running. The `db_session` fixture provides a session with automatic table cleanup after each test.

Unit tests cover parsing logic (geolocation, population fields, column name conversion) and run without Docker.

## Data Quirks

- `TractFIPS` and `CountyFIPS` must be read as strings to preserve leading zeros (Polars `schema_overrides`)
- `TotalPop18plus` has comma-formatted values (e.g., `"1,370"`) — parsed via `_parse_int()`
- `MOBILITY_CrudePrev` has a trailing tab character in the CSV header — column names are stripped during ingestion
- Geolocation is `POINT (longitude latitude)` — longitude comes first

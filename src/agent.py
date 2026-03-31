"""Pydantic AI agent for querying CDC PLACES health data."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database import (
    MEASURES,
    MeasureMetadata,
    TractHealthData,
    get_session,
)
from src.ingest import EMBEDDING_MODEL, OLLAMA_BASE_URL

# ---------------------------------------------------------------------------
# Semantic model loading
# ---------------------------------------------------------------------------

SEMANTIC_MODEL_PATH = Path(__file__).resolve().parent.parent / "semantic_model.yml"


def load_semantic_model(path: Path = SEMANTIC_MODEL_PATH) -> dict[str, Any]:
    """Load the OSI semantic model YAML and return the parsed dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def _extract_measure_context(semantic_model: dict[str, Any]) -> dict[str, str]:
    """Extract ai_context for each measure field from the semantic model.

    Returns a dict mapping measure_id (uppercase) to its ai_context string.
    """
    contexts: dict[str, str] = {}
    for model in semantic_model.get("semantic_models", []):
        for dataset in model.get("datasets", []):
            if dataset.get("name") != "tract_health_data":
                continue
            for f in dataset.get("fields", []):
                name: str = f.get("name", "")
                if name.endswith("_crude_prev"):
                    measure_id = name.replace("_crude_prev", "").upper()
                    ai_ctx = f.get("ai_context", "")
                    if ai_ctx:
                        contexts[measure_id] = ai_ctx.strip()
    return contexts


def _build_system_prompt(semantic_model: dict[str, Any]) -> str:
    """Build the agent system prompt from the OSI semantic model."""
    model_context = ""
    for m in semantic_model.get("semantic_models", []):
        model_context = m.get("ai_context", "")
        break

    measure_contexts = _extract_measure_context(semantic_model)
    measure_list = "\n".join(
        f"  - {mid}: {ctx.splitlines()[0]}"
        for mid, ctx in sorted(measure_contexts.items())
    )

    return (
        "You are a Public Health Analyst specializing in CDC PLACES data.\n\n"
        f"{model_context}\n"
        "Available health measures:\n"
        f"{measure_list}\n\n"
        "Workflow: First use search_measures to find relevant measure codes, "
        "then use get_location_stats to retrieve data. Use calculate_correlation "
        "to explore relationships between measures.\n"
        "Always cite specific measure codes and data values in your responses."
    )


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


@dataclass
class HealthDeps:
    db_session: Session
    ollama_base_url: str = OLLAMA_BASE_URL
    semantic_model: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

# Load semantic model at module level for system prompt construction
_semantic_model = load_semantic_model()

_model = OpenAIChatModel("qwen3.5", provider=OllamaProvider(base_url=f"{OLLAMA_BASE_URL}/v1"))

agent = Agent(
    _model,
    deps_type=HealthDeps,
    system_prompt=_build_system_prompt(_semantic_model),
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _embed_query(text: str, base_url: str = OLLAMA_BASE_URL) -> list[float]:
    """Generate an embedding for a query string using Ollama."""
    response = httpx.post(
        f"{base_url}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": [text]},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Compute Pearson correlation coefficient. Returns None if insufficient data."""
    n = len(xs)
    if n < 3:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    std_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    std_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if std_x == 0 or std_y == 0:
        return None
    return cov / (std_x * std_y)


def _interpret_correlation(r: float) -> str:
    """Return a human-readable interpretation of a Pearson r value."""
    abs_r = abs(r)
    if abs_r < 0.3:
        strength = "weak"
    elif abs_r < 0.7:
        strength = "moderate"
    else:
        strength = "strong"
    direction = "positive" if r > 0 else "negative"
    return f"{strength} {direction}"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@agent.tool
def search_measures(ctx: RunContext[HealthDeps], query: str, top_k: int = 5) -> str:
    """Search CDC PLACES measures by natural language description.

    Use this to find relevant measure codes for a health topic.
    For example, searching 'heart issues' returns CHD, BPHIGH, BPMED, HIGHCHOL.

    Args:
        ctx: Agent context with dependencies.
        query: Natural language description of health topics to search for.
        top_k: Number of results to return (default 5).
    """
    embedding = _embed_query(query, ctx.deps.ollama_base_url)
    session = ctx.deps.db_session

    stmt = (
        select(
            MeasureMetadata,
            MeasureMetadata.embedding.cosine_distance(embedding).label("distance"),
        )
        .order_by("distance")
        .limit(top_k)
    )
    rows = session.execute(stmt).all()

    if not rows:
        return "No matching measures found."

    measure_contexts = _extract_measure_context(ctx.deps.semantic_model)
    lines: list[str] = []
    for meta, distance in rows:
        similarity = 1 - distance
        context = measure_contexts.get(meta.measure_id, meta.description)
        first_line = context.splitlines()[0] if context else meta.description
        lines.append(f"- {meta.measure_id} (similarity={similarity:.2f}): {first_line}")

    return "Matching CDC measures:\n" + "\n".join(lines)


@agent.tool
def get_location_stats(
    ctx: RunContext[HealthDeps],
    measure_ids: list[str],
    state_abbr: str | None = None,
    county_name: str | None = None,
    county_fips: str | None = None,
    tract_fips: str | None = None,
) -> str:
    """Get health statistics for specific CDC measures at a location.

    Provide at least one location filter. Use measure IDs from search_measures.

    Args:
        ctx: Agent context with dependencies.
        measure_ids: List of CDC measure codes (e.g. ['CASTHMA', 'BPHIGH']).
        state_abbr: Two-letter state abbreviation (e.g. 'NY').
        county_name: County name (e.g. 'Kings' for Brooklyn).
        county_fips: Five-digit county FIPS code.
        tract_fips: Eleven-digit census tract FIPS code.
    """
    if not any([state_abbr, county_name, county_fips, tract_fips]):
        return "Error: Provide at least one location filter (state_abbr, county_name, county_fips, or tract_fips)."

    # Validate measure IDs
    normalized = [m.upper() for m in measure_ids]
    invalid = [m for m in normalized if m not in MEASURES]
    if invalid:
        return f"Error: Invalid measure IDs: {', '.join(invalid)}. Use search_measures to find valid codes."

    # Build query
    stmt = select(TractHealthData)
    if state_abbr:
        stmt = stmt.where(TractHealthData.state_abbr == state_abbr.upper())
    if county_name:
        stmt = stmt.where(TractHealthData.county_name == county_name)
    if county_fips:
        stmt = stmt.where(TractHealthData.county_fips == county_fips)
    if tract_fips:
        stmt = stmt.where(TractHealthData.tract_fips == tract_fips)

    session = ctx.deps.db_session
    tracts = session.scalars(stmt).all()

    if not tracts:
        return "No census tracts found for the specified location."

    # Build location label
    first = tracts[0]
    if tract_fips:
        location = f"Tract {tract_fips}, {first.county_name}, {first.state_abbr}"
    elif county_name or county_fips:
        location = f"{first.county_name} County, {first.state_abbr}"
    else:
        location = f"{first.state_desc} ({first.state_abbr})"

    lines: list[str] = [f"Location: {location} — {len(tracts)} census tract(s)\n"]

    for measure_id in normalized:
        col = f"{measure_id.lower()}_crude_prev"
        values = [
            getattr(t, col)
            for t in tracts
            if getattr(t, col, None) is not None
        ]
        if not values:
            lines.append(f"{measure_id}: No data available")
            continue

        mean_val = sum(values) / len(values)
        min_val = min(values)
        max_val = max(values)

        if len(tracts) == 1:
            lines.append(f"{measure_id}: {values[0]:.1f}%")
        else:
            lines.append(
                f"{measure_id}: mean={mean_val:.1f}%, min={min_val:.1f}%, max={max_val:.1f}% "
                f"(n={len(values)} tracts with data)"
            )

    return "\n".join(lines)


@agent.tool
def calculate_correlation(
    ctx: RunContext[HealthDeps],
    measure_a: str,
    measure_b: str,
    state_abbr: str | None = None,
    county_name: str | None = None,
    county_fips: str | None = None,
) -> str:
    """Calculate Pearson correlation between two health measures across census tracts.

    Args:
        ctx: Agent context with dependencies.
        measure_a: First CDC measure code (e.g. 'OBESITY').
        measure_b: Second CDC measure code (e.g. 'DIABETES').
        state_abbr: Filter to a state (e.g. 'NY').
        county_name: Filter to a county.
        county_fips: Filter to a county by FIPS.
    """
    a = measure_a.upper()
    b = measure_b.upper()

    for m in (a, b):
        if m not in MEASURES:
            return f"Error: Invalid measure ID '{m}'. Use search_measures to find valid codes."

    if not any([state_abbr, county_name, county_fips]):
        return "Error: Provide at least one location filter (state_abbr, county_name, or county_fips)."

    stmt = select(TractHealthData)
    if state_abbr:
        stmt = stmt.where(TractHealthData.state_abbr == state_abbr.upper())
    if county_name:
        stmt = stmt.where(TractHealthData.county_name == county_name)
    if county_fips:
        stmt = stmt.where(TractHealthData.county_fips == county_fips)

    session = ctx.deps.db_session
    tracts = session.scalars(stmt).all()

    col_a = f"{a.lower()}_crude_prev"
    col_b = f"{b.lower()}_crude_prev"

    xs: list[float] = []
    ys: list[float] = []
    for t in tracts:
        va = getattr(t, col_a, None)
        vb = getattr(t, col_b, None)
        if va is not None and vb is not None:
            xs.append(va)
            ys.append(vb)

    if len(xs) < 3:
        return f"Insufficient data: only {len(xs)} tract(s) with values for both {a} and {b}."

    r = _pearson(xs, ys)
    if r is None:
        return f"Cannot compute correlation: one or both measures have zero variance across {len(xs)} tracts."

    # Build location label
    first = tracts[0]
    if county_name or county_fips:
        location = f"{first.county_name} County, {first.state_abbr}"
    else:
        location = f"{first.state_desc} ({first.state_abbr})"

    interp = _interpret_correlation(r)
    return (
        f"Correlation between {a} and {b} in {location}:\n"
        f"  Pearson r = {r:.3f} ({interp})\n"
        f"  Based on {len(xs)} census tracts with data for both measures."
    )


# ---------------------------------------------------------------------------
# CLI chat loop
# ---------------------------------------------------------------------------


def chat() -> None:
    """Run an interactive chat loop with the CDC PLACES agent."""
    print("CDC PLACES Health Data Assistant")
    print("Type /quit to exit.\n")

    semantic_model = load_semantic_model()

    with get_session() as session:
        deps = HealthDeps(
            db_session=session,
            semantic_model=semantic_model,
        )
        while True:
            try:
                user_input = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not user_input:
                continue
            if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
                print("Goodbye.")
                break

            result = agent.run_sync(user_input, deps=deps)
            print(f"\n{result.output}\n")


if __name__ == "__main__":
    chat()

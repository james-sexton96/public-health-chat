"""Tests for the CDC PLACES pydantic-ai agent and tools."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from src.agent import (
    HealthDeps,
    _build_system_prompt,
    _embed_query,
    _extract_measure_context,
    _interpret_correlation,
    _pearson,
    agent,
    load_semantic_model,
)
from src.database import MEASURES, MeasureMetadata, TractHealthData


# ---------------------------------------------------------------------------
# Pearson correlation
# ---------------------------------------------------------------------------


class TestPearson:
    def test_perfect_positive(self):
        r = _pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
        assert r is not None
        assert pytest.approx(r, abs=0.001) == 1.0

    def test_perfect_negative(self):
        r = _pearson([1.0, 2.0, 3.0], [6.0, 4.0, 2.0])
        assert r is not None
        assert pytest.approx(r, abs=0.001) == -1.0

    def test_no_correlation(self):
        # Orthogonal-ish data
        r = _pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 1.0, 3.0])
        assert r is not None
        assert abs(r) < 0.5

    def test_insufficient_data(self):
        assert _pearson([1.0, 2.0], [3.0, 4.0]) is None
        assert _pearson([], []) is None

    def test_zero_variance(self):
        assert _pearson([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None


class TestInterpretCorrelation:
    def test_strong_positive(self):
        assert _interpret_correlation(0.85) == "strong positive"

    def test_moderate_negative(self):
        assert _interpret_correlation(-0.5) == "moderate negative"

    def test_weak_positive(self):
        assert _interpret_correlation(0.1) == "weak positive"


# ---------------------------------------------------------------------------
# Semantic model loading
# ---------------------------------------------------------------------------


class TestSemanticModel:
    def test_load_semantic_model(self):
        model = load_semantic_model()
        assert "semantic_models" in model
        assert model["version"] == "0.1.1"
        assert model["semantic_models"][0]["name"] == "cdc_places_2025"

    def test_extract_measure_context(self):
        model = load_semantic_model()
        contexts = _extract_measure_context(model)
        assert "CASTHMA" in contexts
        assert "asthma" in contexts["CASTHMA"].lower()
        # Should have contexts for all measures with _crude_prev fields
        assert len(contexts) == 40

    def test_build_system_prompt_contains_measures(self):
        model = load_semantic_model()
        prompt = _build_system_prompt(model)
        assert "CASTHMA" in prompt
        assert "OBESITY" in prompt
        assert "SDOH" in prompt or "Social Determinants" in prompt


# ---------------------------------------------------------------------------
# Embed query helper
# ---------------------------------------------------------------------------


class TestEmbedQuery:
    def test_calls_ollama_correctly(self):
        fake_embedding = [0.1] * 768

        with patch("src.agent.httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = lambda: None
            mock_post.return_value.json.return_value = {
                "embeddings": [fake_embedding]
            }

            result = _embed_query("heart disease")

        assert result == fake_embedding
        call_args = mock_post.call_args
        assert "/api/embed" in call_args[0][0]
        payload = call_args[1]["json"]
        assert payload["model"] == "nomic-embed-text"
        assert payload["input"] == ["heart disease"]


# ---------------------------------------------------------------------------
# Tool: search_measures
# ---------------------------------------------------------------------------


class TestSearchMeasures:
    def test_formats_output(self):
        """Test search_measures with mocked DB and embeddings."""
        from src.agent import search_measures

        mock_meta = MagicMock()
        mock_meta.measure_id = "CASTHMA"
        mock_meta.description = "Current asthma among adults"

        mock_session = MagicMock()
        mock_session.execute.return_value.all.return_value = [
            (mock_meta, 0.15)  # distance=0.15 -> similarity=0.85
        ]

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(
            db_session=mock_session,
            semantic_model=load_semantic_model(),
        )

        with patch("src.agent._embed_query", return_value=[0.1] * 768):
            result = search_measures(mock_ctx, "breathing problems")

        assert "CASTHMA" in result
        assert "0.85" in result


# ---------------------------------------------------------------------------
# Tool: get_location_stats
# ---------------------------------------------------------------------------


class TestGetLocationStats:
    def test_validates_measure_ids(self):
        from src.agent import get_location_stats

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=MagicMock())

        result = get_location_stats(
            mock_ctx,
            measure_ids=["INVALID_MEASURE"],
            state_abbr="NY",
        )
        assert "Error" in result
        assert "INVALID_MEASURE" in result

    def test_requires_location_filter(self):
        from src.agent import get_location_stats

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=MagicMock())

        result = get_location_stats(
            mock_ctx,
            measure_ids=["CASTHMA"],
        )
        assert "Error" in result
        assert "location" in result.lower()

    def test_aggregates_correctly(self):
        """Test mean/min/max calculation with mock tract data."""
        from src.agent import get_location_stats

        # Create mock tracts with known values
        tracts = []
        for val in [10.0, 20.0, 30.0]:
            t = MagicMock()
            t.state_abbr = "NY"
            t.state_desc = "New York"
            t.county_name = "Kings"
            t.casthma_crude_prev = val
            tracts.append(t)

        mock_session = MagicMock()
        mock_session.scalars.return_value.all.return_value = tracts

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=mock_session)

        result = get_location_stats(
            mock_ctx,
            measure_ids=["CASTHMA"],
            county_name="Kings",
            state_abbr="NY",
        )
        assert "mean=20.0%" in result
        assert "min=10.0%" in result
        assert "max=30.0%" in result


# ---------------------------------------------------------------------------
# Tool: calculate_correlation
# ---------------------------------------------------------------------------


class TestCalculateCorrelation:
    def test_validates_measure_ids(self):
        from src.agent import calculate_correlation

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=MagicMock())

        result = calculate_correlation(
            mock_ctx,
            measure_a="INVALID",
            measure_b="OBESITY",
            state_abbr="NY",
        )
        assert "Error" in result

    def test_requires_location(self):
        from src.agent import calculate_correlation

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=MagicMock())

        result = calculate_correlation(
            mock_ctx,
            measure_a="OBESITY",
            measure_b="DIABETES",
        )
        assert "Error" in result

    def test_output_format(self):
        """Test correlation output with mock data."""
        from src.agent import calculate_correlation

        # Create tracts with perfectly correlated measures
        tracts = []
        for i in range(10):
            t = MagicMock()
            t.state_abbr = "NY"
            t.state_desc = "New York"
            t.county_name = "Kings"
            t.obesity_crude_prev = 20.0 + i * 2.0
            t.diabetes_crude_prev = 10.0 + i * 1.0
            tracts.append(t)

        mock_session = MagicMock()
        mock_session.scalars.return_value.all.return_value = tracts

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=mock_session)

        result = calculate_correlation(
            mock_ctx,
            measure_a="OBESITY",
            measure_b="DIABETES",
            county_name="Kings",
            state_abbr="NY",
        )
        assert "Pearson r = 1.000" in result
        assert "strong positive" in result
        assert "10 census tracts" in result


# ---------------------------------------------------------------------------
# Integration tests (require Docker)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestSearchMeasuresIntegration:
    def test_finds_relevant_measures(self, seeded_db_session, semantic_model):
        from src.agent import search_measures

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(
            db_session=seeded_db_session,
            semantic_model=semantic_model,
        )

        # Use a dummy embedding that's closer to the CASTHMA embedding ([0.2]*768)
        with patch("src.agent._embed_query", return_value=[0.2] * 768):
            result = search_measures(mock_ctx, "asthma")

        assert "CASTHMA" in result


@pytest.mark.integration
class TestGetLocationStatsIntegration:
    def test_returns_stats_for_county(self, seeded_db_session):
        from src.agent import get_location_stats

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=seeded_db_session)

        result = get_location_stats(
            mock_ctx,
            measure_ids=["ACCESS2"],
            state_abbr="AL",
            county_name="Autauga",
        )
        assert "Autauga" in result
        assert "ACCESS2" in result
        assert "3 census tract" in result


@pytest.mark.integration
class TestCalculateCorrelationIntegration:
    def test_zero_variance_handled(self, seeded_db_session):
        """Fixture data has identical measure values per tract, so variance is zero."""
        from src.agent import calculate_correlation

        mock_ctx = MagicMock()
        mock_ctx.deps = HealthDeps(db_session=seeded_db_session)

        result = calculate_correlation(
            mock_ctx,
            measure_a="ACCESS2",
            measure_b="ARTHRITIS",
            state_abbr="AL",
        )
        # Fixture rows have identical values per measure -> zero variance
        assert "zero variance" in result or "Pearson r" in result


# ---------------------------------------------------------------------------
# Agent wiring test
# ---------------------------------------------------------------------------


class TestAgentWiring:
    def test_agent_has_expected_tools(self):
        tool_names = set(agent._function_toolset.tools.keys())
        assert "search_measures" in tool_names
        assert "get_location_stats" in tool_names
        assert "calculate_correlation" in tool_names

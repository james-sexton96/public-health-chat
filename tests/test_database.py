"""Tests for database schema and ORM models."""

from __future__ import annotations

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database import MEASURES, MeasureMetadata, TractHealthData


@pytest.mark.integration
class TestSchema:
    def test_tables_created(self, db_engine):
        table_names = inspect(db_engine).get_table_names()
        assert "tract_health_data" in table_names
        assert "measure_metadata" in table_names

    def test_pgvector_extension_enabled(self, db_engine):
        with db_engine.connect() as conn:
            result = conn.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            row = result.fetchone()
        assert row is not None
        assert row[0] == "vector"

    def test_tract_health_data_has_all_measure_columns(self, db_engine):
        columns = {
            col["name"] for col in inspect(db_engine).get_columns("tract_health_data")
        }
        for measure in MEASURES:
            prev_col = f"{measure.lower()}_crude_prev"
            ci_col = f"{measure.lower()}_crude_95ci"
            assert prev_col in columns, f"Missing column {prev_col}"
            assert ci_col in columns, f"Missing column {ci_col}"

    def test_tract_fips_uniqueness_constraint(self, db_session: Session):
        row1 = TractHealthData(
            state_abbr="AL",
            state_desc="Alabama",
            county_name="Autauga",
            county_fips="01001",
            tract_fips="01001020100",
        )
        row2 = TractHealthData(
            state_abbr="AL",
            state_desc="Alabama",
            county_name="Autauga",
            county_fips="01001",
            tract_fips="01001020100",
        )
        db_session.add(row1)
        db_session.flush()
        db_session.add(row2)
        with pytest.raises(IntegrityError):
            db_session.flush()

    def test_measure_metadata_has_vector_column(self, db_engine):
        columns = {
            col["name"]: col
            for col in inspect(db_engine).get_columns("measure_metadata")
        }
        assert "embedding" in columns

    def test_measure_id_uniqueness_constraint(self, db_session: Session):
        m1 = MeasureMetadata(
            measure_id="CASTHMA",
            full_name="CASTHMA_CrudePrev",
            description="Asthma prevalence",
        )
        m2 = MeasureMetadata(
            measure_id="CASTHMA",
            full_name="CASTHMA_CrudePrev",
            description="Asthma prevalence duplicate",
        )
        db_session.add(m1)
        db_session.flush()
        db_session.add(m2)
        with pytest.raises(IntegrityError):
            db_session.flush()

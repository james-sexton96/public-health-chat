"""Shared test fixtures for CDC PLACES tests."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.database import Base, MeasureMetadata, TractHealthData, init_db

# ---------------------------------------------------------------------------
# Sample CSV data (5 rows from the real dataset, trimmed for readability)
# ---------------------------------------------------------------------------

SAMPLE_CSV_HEADER = (
    '"StateAbbr","StateDesc","CountyName","CountyFIPS","TractFIPS",'
    '"TotalPopulation","TotalPop18plus",'
    '"ACCESS2_CrudePrev","ACCESS2_Crude95CI",'
    '"ARTHRITIS_CrudePrev","ARTHRITIS_Crude95CI",'
    '"BINGE_CrudePrev","BINGE_Crude95CI",'
    '"BPHIGH_CrudePrev","BPHIGH_Crude95CI",'
    '"BPMED_CrudePrev","BPMED_Crude95CI",'
    '"CANCER_CrudePrev","CANCER_Crude95CI",'
    '"CASTHMA_CrudePrev","CASTHMA_Crude95CI",'
    '"CHD_CrudePrev","CHD_Crude95CI",'
    '"CHECKUP_CrudePrev","CHECKUP_Crude95CI",'
    '"CHOLSCREEN_CrudePrev","CHOLSCREEN_Crude95CI",'
    '"COLON_SCREEN_CrudePrev","COLON_SCREEN_Crude95CI",'
    '"COPD_CrudePrev","COPD_Crude95CI",'
    '"CSMOKING_CrudePrev","CSMOKING_Crude95CI",'
    '"DENTAL_CrudePrev","DENTAL_Crude95CI",'
    '"DEPRESSION_CrudePrev","DEPRESSION_Crude95CI",'
    '"DIABETES_CrudePrev","DIABETES_Crude95CI",'
    '"GHLTH_CrudePrev","GHLTH_Crude95CI",'
    '"HIGHCHOL_CrudePrev","HIGHCHOL_Crude95CI",'
    '"LPA_CrudePrev","LPA_Crude95CI",'
    '"MAMMOUSE_CrudePrev","MAMMOUSE_Crude95CI",'
    '"MHLTH_CrudePrev","MHLTH_Crude95CI",'
    '"OBESITY_CrudePrev","OBESITY_Crude95CI",'
    '"PHLTH_CrudePrev","PHLTH_Crude95CI",'
    '"SLEEP_CrudePrev","SLEEP_Crude95CI",'
    '"STROKE_CrudePrev","STROKE_Crude95CI",'
    '"TEETHLOST_CrudePrev","TEETHLOST_Crude95CI",'
    '"HEARING_CrudePrev","HEARING_Crude95CI",'
    '"VISION_CrudePrev","VISION_Crude95CI",'
    '"COGNITION_CrudePrev","COGNITION_Crude95CI",'
    '"MOBILITY_CrudePrev\t","MOBILITY_Crude95CI",'
    '"SELFCARE_CrudePrev","SELFCARE_Crude95CI",'
    '"INDEPLIVE_CrudePrev","INDEPLIVE_Crude95CI",'
    '"DISABILITY_CrudePrev","DISABILITY_Crude95CI",'
    '"LONELINESS_CrudePrev","LONELINESS_Crude95CI",'
    '"FOODSTAMP_CrudePrev","FOODSTAMP_Crude95CI",'
    '"FOODINSECU_CrudePrev","FOODINSECU_Crude95CI",'
    '"HOUSINSECU_CrudePrev","HOUSINSECU_Crude95CI",'
    '"SHUTUTILITY_CrudePrev","SHUTUTILITY_Crude95CI",'
    '"LACKTRPT_CrudePrev","LACKTRPT_Crude95CI",'
    '"EMOTIONSPT_CrudePrev","EMOTIONSPT_Crude95CI",'
    '"Geolocation"'
)


def _make_row(
    state: str,
    county: str,
    fips: str,
    total_pop: str,
    pop18: str,
    geo: str,
) -> str:
    """Build a CSV row with dummy measure values."""
    # 40 measures x 2 columns (prev + CI) = 80 fields
    measure_values = []
    for i in range(40):
        prev = f"{10.0 + i * 0.5:.1f}"
        ci = f"({10.0 + i * 0.5 - 1:.1f}, {10.0 + i * 0.5 + 1:.1f})"
        measure_values.extend([prev, ci])

    fields = [
        f'"{state}"', '"Alabama"', f'"{county}"', '"01001"', f'"{fips}"',
        f'"{total_pop}"', f'"{pop18}"',
    ]
    fields.extend([f'"{v}"' for v in measure_values])
    fields.append(f'"{geo}"')
    return ",".join(fields)


SAMPLE_CSV_ROWS = [
    _make_row("AL", "Autauga", "01001020100", "1775", "1,370", "POINT (-86.49 32.48)"),
    _make_row("AL", "Autauga", "01001020200", "2055", "1,584", "POINT (-86.47 32.47)"),
    _make_row("AL", "Autauga", "01001020300", "3216", "2,485", "POINT (-86.46 32.47)"),
    _make_row("AL", "Elmore", "01001020400", "4246", "3,344", "POINT (-86.44 32.47)"),
    _make_row("AL", "Elmore", "01001020500", "4322", "3,369", "POINT (-86.42 32.45)"),
]

SAMPLE_CSV = SAMPLE_CSV_HEADER + "\n" + "\n".join(SAMPLE_CSV_ROWS) + "\n"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def db_engine():
    """Create a test PostgreSQL+pgvector engine using testcontainers."""
    try:
        import docker
        docker.from_env().ping()
    except Exception:
        pytest.skip("Docker is not available")

    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg17") as postgres:
        url = postgres.get_connection_url()
        # testcontainers returns psycopg2 scheme; replace with psycopg (v3)
        url = url.replace("psycopg2", "psycopg")
        eng = create_engine(url)
        init_db(eng)
        yield eng
        eng.dispose()


@pytest.fixture
def db_session(db_engine):
    """Provide a session with table cleanup after each test."""
    session = Session(db_engine)
    yield session
    session.close()
    # Clean up tables after each test
    with db_engine.connect() as conn:
        conn.execute(TractHealthData.__table__.delete())
        conn.execute(MeasureMetadata.__table__.delete())
        conn.commit()


@pytest.fixture
def sample_csv_path(tmp_path: Path) -> Path:
    """Write sample CSV to a temp file and return the path."""
    csv_file = tmp_path / "sample_places.csv"
    csv_file.write_text(SAMPLE_CSV)
    return csv_file


@pytest.fixture(scope="session")
def data_dict_path() -> Path:
    return Path(__file__).parent.parent / "data" / "CDC_places_data_dictionary.csv"


@pytest.fixture(scope="session")
def semantic_model() -> dict:
    """Load the OSI semantic model YAML."""
    from src.agent import load_semantic_model
    return load_semantic_model()


@pytest.fixture
def seeded_db_session(db_session, sample_csv_path):
    """DB session pre-loaded with 5 tract rows and 2 measure metadata rows."""
    from src.ingest import load_tract_data

    load_tract_data(db_session, sample_csv_path)

    # Insert measure metadata with dummy embeddings
    db_session.execute(
        MeasureMetadata.__table__.insert(),
        [
            {
                "measure_id": "ACCESS2",
                "full_name": "ACCESS2_CrudePrev",
                "description": "Lack of health insurance among adults aged 18-64",
                "data_year": "2023",
                "embedding": [0.1] * 768,
            },
            {
                "measure_id": "CASTHMA",
                "full_name": "CASTHMA_CrudePrev",
                "description": "Current asthma among adults",
                "data_year": "2023",
                "embedding": [0.2] * 768,
            },
        ],
    )
    db_session.commit()
    return db_session

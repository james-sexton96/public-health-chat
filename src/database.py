"""Database engine, session factory, and ORM models for CDC PLACES data."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel
from sqlalchemy import (
    Engine,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    sessionmaker,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class Settings(BaseModel):
    database_url: str = (
        "postgresql+psycopg://cdc_user:cdc_password@localhost:5432/cdc_places"
    )


# ---------------------------------------------------------------------------
# Engine / Session
# ---------------------------------------------------------------------------

_settings = Settings()
engine = create_engine(_settings.database_url)
SessionLocal = sessionmaker(bind=engine)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Authoritative list of CDC PLACES measure IDs (40 measures)
# ---------------------------------------------------------------------------

MEASURES: list[str] = [
    "ACCESS2",
    "ARTHRITIS",
    "BINGE",
    "BPHIGH",
    "BPMED",
    "CANCER",
    "CASTHMA",
    "CHD",
    "CHECKUP",
    "CHOLSCREEN",
    "COLON_SCREEN",
    "COPD",
    "CSMOKING",
    "DENTAL",
    "DEPRESSION",
    "DIABETES",
    "GHLTH",
    "HIGHCHOL",
    "LPA",
    "MAMMOUSE",
    "MHLTH",
    "OBESITY",
    "PHLTH",
    "SLEEP",
    "STROKE",
    "TEETHLOST",
    "HEARING",
    "VISION",
    "COGNITION",
    "MOBILITY",
    "SELFCARE",
    "INDEPLIVE",
    "DISABILITY",
    "LONELINESS",
    "FOODSTAMP",
    "FOODINSECU",
    "HOUSINSECU",
    "SHUTUTILITY",
    "LACKTRPT",
    "EMOTIONSPT",
]

# ---------------------------------------------------------------------------
# ORM Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# TractHealthData – wide table, one row per census tract
# ---------------------------------------------------------------------------

class TractHealthData(Base):
    __tablename__ = "tract_health_data"

    id: Mapped[int] = mapped_column(primary_key=True)
    state_abbr: Mapped[str] = mapped_column(String(2), index=True)
    state_desc: Mapped[str] = mapped_column(String(50))
    county_name: Mapped[str] = mapped_column(String(100))
    county_fips: Mapped[str] = mapped_column(String(5), index=True)
    tract_fips: Mapped[str] = mapped_column(String(11), unique=True, index=True)
    total_population: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_pop_18plus: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)


# Programmatically add the 40 measure columns (crude_prev + crude_95ci each)
for _measure in MEASURES:
    _col_prev = f"{_measure.lower()}_crude_prev"
    _col_ci = f"{_measure.lower()}_crude_95ci"

    setattr(
        TractHealthData,
        _col_prev,
        mapped_column(_col_prev, Float, nullable=True, default=None),
    )
    setattr(
        TractHealthData,
        _col_ci,
        mapped_column(_col_ci, String(30), nullable=True, default=None),
    )


# ---------------------------------------------------------------------------
# MeasureMetadata – one row per CDC measure, with embedding for RAG search
# ---------------------------------------------------------------------------

class MeasureMetadata(Base):
    __tablename__ = "measure_metadata"

    id: Mapped[int] = mapped_column(primary_key=True)
    measure_id: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    data_year: Mapped[str | None] = mapped_column(String(4), nullable=True)
    embedding: Mapped[Any] = mapped_column(Vector(768), nullable=True)


# ---------------------------------------------------------------------------
# DB initialisation helper
# ---------------------------------------------------------------------------

def init_db(eng: Engine | None = None) -> None:
    """Enable pgvector extension and create all tables."""
    eng = eng or engine
    with eng.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    Base.metadata.create_all(eng)

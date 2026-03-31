"""Ingest CDC PLACES CSV data into PostgreSQL with pgvector embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import httpx
import polars as pl
from sqlalchemy import insert
from sqlalchemy.orm import Session

from src.database import (
    MEASURES,
    MeasureMetadata,
    TractHealthData,
    engine,
    get_session,
    init_db,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DICT_PATH = DATA_DIR / "CDC_places_data_dictionary.csv"
TRACT_CSV_PATH = next(DATA_DIR.glob("PLACES__Census_Tract_Data_*.csv"), None)

OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 5_000

# ---------------------------------------------------------------------------
# Data dictionary parsing
# ---------------------------------------------------------------------------


@dataclass
class MeasureInfo:
    measure_id: str
    full_name: str
    description: str
    data_year: str | None = None


def parse_data_dictionary(path: Path) -> dict[str, MeasureInfo]:
    """Parse the CDC data dictionary CSV and return measure metadata.

    Filters to _CrudePrev rows, extracts the measure ID, full name,
    description, and data year from each entry.
    """
    df = pl.read_csv(path)
    # Strip whitespace from column names (MOBILITY has trailing tab)
    df = df.rename({col: col.strip() for col in df.columns})

    crude_prev = df.filter(pl.col("Field Name").str.contains("_CrudePrev"))

    measures: dict[str, MeasureInfo] = {}
    for row in crude_prev.iter_rows(named=True):
        field_name: str = row["Field Name"].strip()
        measure_id = field_name.replace("_CrudePrev", "")
        description: str = row["Description"]

        # Extract year from description (e.g., "2023" or "2022")
        year_match = re.search(r"(\d{4})", description)
        data_year = year_match.group(1) if year_match else None

        measures[measure_id] = MeasureInfo(
            measure_id=measure_id,
            full_name=field_name,
            description=description,
            data_year=data_year,
        )

    return measures


# ---------------------------------------------------------------------------
# Tract data loading
# ---------------------------------------------------------------------------


def _csv_col_to_db_col(csv_col: str) -> str:
    """Convert CSV column name to database column name.

    Examples:
        ACCESS2_CrudePrev -> access2_crude_prev
        ACCESS2_Crude95CI -> access2_crude_95ci
    """
    col = csv_col.strip()
    col = col.replace("_CrudePrev", "_crude_prev")
    col = col.replace("_Crude95CI", "_crude_95ci")
    return col.lower()


def _parse_geolocation(geo_str: str | None) -> tuple[float | None, float | None]:
    """Extract (latitude, longitude) from 'POINT (lon lat)' string."""
    if not geo_str:
        return None, None
    match = re.match(r"POINT \((-?[\d.]+)\s+(-?[\d.]+)\)", geo_str)
    if not match:
        return None, None
    lon, lat = float(match.group(1)), float(match.group(2))
    return lat, lon


def _parse_int(value: str | int | None) -> int | None:
    """Parse an integer that may have commas (e.g., '1,370')."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    cleaned = str(value).replace(",", "").strip()
    if not cleaned:
        return None
    return int(cleaned)


def _parse_float(value: str | float | int | None) -> float | None:
    """Parse a float value, handling empty strings and None."""
    if value is None:
        return None
    if isinstance(value, float):
        return value
    if isinstance(value, int):
        return float(value)
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return float(cleaned)


def load_tract_data(session: Session, csv_path: Path) -> int:
    """Load the PLACES census tract CSV into the tract_health_data table.

    Returns the number of rows inserted.
    """
    df = pl.read_csv(
        csv_path,
        infer_schema_length=10_000,
        schema_overrides={
            "TractFIPS": pl.Utf8,
            "CountyFIPS": pl.Utf8,
            "TotalPopulation": pl.Utf8,
            "TotalPop18plus": pl.Utf8,
        },
    )
    # Strip whitespace from column names
    df = df.rename({col: col.strip() for col in df.columns})

    total_inserted = 0

    for chunk_start in range(0, len(df), CHUNK_SIZE):
        chunk = df.slice(chunk_start, CHUNK_SIZE)
        rows: list[dict[str, object]] = []

        for row in chunk.iter_rows(named=True):
            lat, lon = _parse_geolocation(str(row.get("Geolocation", "")))

            record: dict[str, object] = {
                "state_abbr": row["StateAbbr"],
                "state_desc": row["StateDesc"],
                "county_name": row["CountyName"],
                "county_fips": row["CountyFIPS"],
                "tract_fips": row["TractFIPS"],
                "total_population": _parse_int(row.get("TotalPopulation")),
                "total_pop_18plus": _parse_int(row.get("TotalPop18plus")),
                "latitude": lat,
                "longitude": lon,
            }

            # Add measure columns
            for measure in MEASURES:
                csv_prev = f"{measure}_CrudePrev"
                csv_ci = f"{measure}_Crude95CI"
                db_prev = f"{measure.lower()}_crude_prev"
                db_ci = f"{measure.lower()}_crude_95ci"

                record[db_prev] = _parse_float(row.get(csv_prev))
                record[db_ci] = row.get(csv_ci)

            rows.append(record)

        session.execute(insert(TractHealthData), rows)
        session.flush()
        total_inserted += len(rows)
        print(f"  Inserted {total_inserted:,} / {len(df):,} rows")

    return total_inserted


# ---------------------------------------------------------------------------
# Embeddings via Ollama
# ---------------------------------------------------------------------------


def generate_embeddings(
    measures: dict[str, MeasureInfo],
    base_url: str = OLLAMA_BASE_URL,
) -> dict[str, list[float]]:
    """Generate embeddings for each measure description using Ollama.

    Calls the Ollama /api/embed endpoint with nomic-embed-text in a single
    batch request.
    """
    ids = list(measures.keys())
    texts = [
        f"{m.measure_id}: {m.description}" for m in measures.values()
    ]

    response = httpx.post(
        f"{base_url}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": texts},
        timeout=120.0,
    )
    response.raise_for_status()
    embeddings: list[list[float]] = response.json()["embeddings"]

    return dict(zip(ids, embeddings))


# ---------------------------------------------------------------------------
# Measure metadata loading
# ---------------------------------------------------------------------------


def load_measure_metadata(
    session: Session,
    measures: dict[str, MeasureInfo],
    embeddings: dict[str, list[float]],
) -> int:
    """Insert measure metadata rows with their vector embeddings."""
    rows = [
        {
            "measure_id": info.measure_id,
            "full_name": info.full_name,
            "description": info.description,
            "data_year": info.data_year,
            "embedding": embeddings.get(info.measure_id),
        }
        for info in measures.values()
    ]

    session.execute(insert(MeasureMetadata), rows)
    session.flush()
    return len(rows)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full ingestion pipeline."""
    print("Initialising database...")
    init_db(engine)

    data_dict_path = DATA_DICT_PATH
    csv_path = TRACT_CSV_PATH
    if csv_path is None:
        msg = f"No PLACES CSV found in {DATA_DIR}"
        raise FileNotFoundError(msg)

    print(f"Parsing data dictionary from {data_dict_path}...")
    measures = parse_data_dictionary(data_dict_path)
    print(f"  Found {len(measures)} measures")

    print(f"Loading tract data from {csv_path.name}...")
    with get_session() as session:
        count = load_tract_data(session, csv_path)
    print(f"  Loaded {count:,} census tracts")

    print("Generating embeddings via Ollama...")
    embeddings = generate_embeddings(measures)
    print(f"  Generated embeddings for {len(embeddings)} measures")

    print("Loading measure metadata...")
    with get_session() as session:
        meta_count = load_measure_metadata(session, measures, embeddings)
    print(f"  Loaded {meta_count} measure metadata rows")

    print("Ingestion complete.")


if __name__ == "__main__":
    main()

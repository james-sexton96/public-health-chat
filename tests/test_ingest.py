"""Tests for the ingestion pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database import MEASURES, MeasureMetadata, TractHealthData
from src.ingest import (
    MeasureInfo,
    _csv_col_to_db_col,
    _parse_float,
    _parse_geolocation,
    _parse_int,
    generate_embeddings,
    load_measure_metadata,
    load_tract_data,
    parse_data_dictionary,
)


class TestParseDataDictionary:
    def test_returns_all_measures(self, data_dict_path: Path):
        measures = parse_data_dictionary(data_dict_path)
        assert len(measures) == 40

    def test_casthma_present_and_correct(self, data_dict_path: Path):
        measures = parse_data_dictionary(data_dict_path)
        assert "CASTHMA" in measures
        assert "asthma" in measures["CASTHMA"].description.lower()

    def test_extracts_year(self, data_dict_path: Path):
        measures = parse_data_dictionary(data_dict_path)
        # Most measures are 2023, some are 2022
        assert measures["CASTHMA"].data_year == "2023"
        assert measures["DENTAL"].data_year == "2022"

    def test_measure_ids_match_database_list(self, data_dict_path: Path):
        measures = parse_data_dictionary(data_dict_path)
        assert set(measures.keys()) == set(MEASURES)


class TestColumnNameConversion:
    def test_crude_prev_conversion(self):
        assert _csv_col_to_db_col("ACCESS2_CrudePrev") == "access2_crude_prev"

    def test_crude_95ci_conversion(self):
        assert _csv_col_to_db_col("ACCESS2_Crude95CI") == "access2_crude_95ci"

    def test_strips_whitespace(self):
        assert _csv_col_to_db_col("MOBILITY_CrudePrev\t") == "mobility_crude_prev"


class TestGeolocationParsing:
    def test_valid_point(self):
        lat, lon = _parse_geolocation("POINT (-86.4915648 32.4819731)")
        assert pytest.approx(lat, abs=0.0001) == 32.4819731
        assert pytest.approx(lon, abs=0.0001) == -86.4915648

    def test_none_input(self):
        assert _parse_geolocation(None) == (None, None)

    def test_empty_string(self):
        assert _parse_geolocation("") == (None, None)

    def test_malformed_input(self):
        assert _parse_geolocation("not a point") == (None, None)


class TestPopulationParsing:
    def test_int_with_commas(self):
        assert _parse_int("1,370") == 1370

    def test_plain_int(self):
        assert _parse_int(1775) == 1775

    def test_string_int(self):
        assert _parse_int("1775") == 1775

    def test_none(self):
        assert _parse_int(None) is None

    def test_empty_string(self):
        assert _parse_int("") is None


class TestFloatParsing:
    def test_float_value(self):
        assert _parse_float("9.7") == 9.7

    def test_int_value(self):
        assert _parse_float(10) == 10.0

    def test_none(self):
        assert _parse_float(None) is None

    def test_empty_string(self):
        assert _parse_float("") is None


@pytest.mark.integration
class TestLoadTractData:
    def test_inserts_correct_row_count(
        self, db_session: Session, sample_csv_path: Path
    ):
        count = load_tract_data(db_session, sample_csv_path)
        assert count == 5

    def test_data_values_correct(self, db_session: Session, sample_csv_path: Path):
        load_tract_data(db_session, sample_csv_path)
        row = db_session.execute(
            select(TractHealthData).where(
                TractHealthData.tract_fips == "01001020100"
            )
        ).scalar_one()

        assert row.state_abbr == "AL"
        assert row.county_name == "Autauga"
        assert row.total_population == 1775
        assert row.total_pop_18plus == 1370
        assert pytest.approx(row.latitude, abs=0.01) == 32.48
        assert pytest.approx(row.longitude, abs=0.01) == -86.49
        # First measure: ACCESS2 crude prev = 10.0 (from fixture)
        assert pytest.approx(row.access2_crude_prev, abs=0.01) == 10.0

    def test_duplicate_tract_fips_raises(
        self, db_session: Session, sample_csv_path: Path
    ):
        load_tract_data(db_session, sample_csv_path)
        with pytest.raises(Exception):
            load_tract_data(db_session, sample_csv_path)


class TestGenerateEmbeddings:
    def test_returns_embeddings_for_all_measures(self):
        measures = {
            "CASTHMA": MeasureInfo(
                measure_id="CASTHMA",
                full_name="CASTHMA_CrudePrev",
                description="Crude prevalence of current asthma among adults, 2023",
            ),
            "BINGE": MeasureInfo(
                measure_id="BINGE",
                full_name="BINGE_CrudePrev",
                description="Crude prevalence of binge drinking among adults, 2023",
            ),
        }

        fake_embeddings = [[0.1] * 768, [0.2] * 768]
        fake_response = {"embeddings": fake_embeddings}

        with patch("src.ingest.httpx.post") as mock_post:
            mock_post.return_value.status_code = 200
            mock_post.return_value.raise_for_status = lambda: None
            mock_post.return_value.json.return_value = fake_response

            result = generate_embeddings(measures)

        assert set(result.keys()) == {"CASTHMA", "BINGE"}
        assert len(result["CASTHMA"]) == 768
        assert len(result["BINGE"]) == 768

        # Verify the API was called correctly
        call_args = mock_post.call_args
        assert "nomic-embed-text" in str(call_args)


@pytest.mark.integration
class TestLoadMeasureMetadata:
    def test_inserts_metadata_rows(self, db_session: Session):
        measures = {
            "CASTHMA": MeasureInfo(
                measure_id="CASTHMA",
                full_name="CASTHMA_CrudePrev",
                description="Asthma prevalence",
                data_year="2023",
            ),
        }
        embeddings = {"CASTHMA": [0.1] * 768}

        count = load_measure_metadata(db_session, measures, embeddings)
        assert count == 1

        row = db_session.execute(
            select(MeasureMetadata).where(
                MeasureMetadata.measure_id == "CASTHMA"
            )
        ).scalar_one()

        assert row.full_name == "CASTHMA_CrudePrev"
        assert row.description == "Asthma prevalence"
        assert row.data_year == "2023"
        assert row.embedding is not None

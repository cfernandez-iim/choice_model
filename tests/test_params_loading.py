import math
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from IIM_core_model.utils.params_loading import (
    expand_beta_by_year,
    initialize_inputs,
    initialize_seg_params,
)

BETA_INITIAL = {
    "Period": ["AM", "MD", "PM", "NT"],
    1: [3.3499, 3.3532, 3.5185, 3.5218],
    2: [0.715, 0.708, 0.592, 0.708],
}
YEARS = [2025, 2032, 2040, 2050]
_HOUR_TO_PERIOD = {
    0: "Night", 1: "Night", 2: "Night", 3: "Night", 4: "Night", 5: "Night",
    6: "AM-Early", 7: "AM-Peak", 8: "AM-Peak", 9: "AM-Shoulder",
    10: "MD", 11: "MD", 12: "MD", 13: "MD", 14: "MD",
    15: "PM-Shoulder", 16: "PM-Peak", 17: "PM-Peak", 18: "PM-Peak",
    19: "PM-Late", 20: "PM-Late", 21: "PM-Late", 22: "Night", 23: "Night",
}
SAMPLE_CONFIG = {"hourly": True, "hour_to_period": _HOUR_TO_PERIOD}
SAMPLE_CONFIG_NON_HOURLY = {"hourly": False, "hour_to_period": _HOUR_TO_PERIOD}
GROWTH = 1.02


class TestExpandBetaByYear:
    def test_returns_all_years(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, YEARS)
        assert set(result.keys()) == set(YEARS)

    def test_first_year_is_copy_of_base(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, YEARS)
        assert result[2025] == list(BETA_INITIAL[1])

    def test_first_year_not_mutated_by_base(self):
        template = {"Period": ["AM"], 1: [1.0, 2.0], 2: [0.5]}
        result = expand_beta_by_year(template, 1.05, [2025, 2030])
        original = list(template[1])
        result[2025][0] = 999
        assert template[1] == original

    def test_subsequent_year_formula(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, YEARS)
        log_g = math.log(GROWTH)
        for year in YEARS[1:]:
            expected = [v + log_g * (year - 2025) for v in BETA_INITIAL[1]]
            assert result[year] == pytest.approx(expected)

    def test_growth_1_leaves_values_unchanged(self):
        result = expand_beta_by_year(BETA_INITIAL, 1.0, YEARS)
        base = list(BETA_INITIAL[1])
        for year in YEARS:
            assert result[year] == pytest.approx(base)

    def test_single_year_list(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, [2025])
        assert result == {2025: list(BETA_INITIAL[1])}

    def test_output_length_matches_base_values(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, YEARS)
        for year, values in result.items():
            assert len(values) == len(BETA_INITIAL[1])

    def test_key_1_used_not_key_2(self):
        result = expand_beta_by_year(BETA_INITIAL, GROWTH, [2025])
        assert result[2025] == list(BETA_INITIAL[1])
        assert result[2025] != list(BETA_INITIAL[2])


class TestInitializeSegParams:
    def _make_xlsx(self, df: pd.DataFrame) -> str:
        f = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        f.close()
        df.to_excel(f.name, index=False)
        return f.name

    def test_returns_dataframe(self):
        path = self._make_xlsx(pd.DataFrame({"a": [1, 3], "b": [2, 4]}))
        try:
            result = initialize_seg_params(path)
            assert isinstance(result, pd.DataFrame)
        finally:
            os.unlink(path)

    def test_correct_shape(self):
        path = self._make_xlsx(pd.DataFrame({"a": [1, 4], "b": [2, 5], "c": [3, 6]}))
        try:
            result = initialize_seg_params(path)
            assert result.shape == (2, 3)
        finally:
            os.unlink(path)

    def test_correct_columns(self):
        path = self._make_xlsx(pd.DataFrame({"seg": [1], "value": [0.5]}))
        try:
            result = initialize_seg_params(path)
            assert list(result.columns) == ["seg", "value"]
        finally:
            os.unlink(path)

    def test_correct_values(self):
        path = self._make_xlsx(pd.DataFrame({"x": [10, 30], "y": [20, 40]}))
        try:
            result = initialize_seg_params(path)
            assert result["x"].tolist() == [10, 30]
            assert result["y"].tolist() == [20, 40]
        finally:
            os.unlink(path)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            initialize_seg_params("nonexistent_file.xlsx")


class TestInitializeInputs:
    def _make_workbook(self, sheets: dict) -> str:
        f = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        f.close()
        with pd.ExcelWriter(f.name) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
        return f.name

    def _sample_sheets(self) -> dict:
        return {
            "supression": pd.DataFrame(
                {"Unnamed: 0": ["Night", "AM-Peak"], 2025: [0.9, 1.2], 2050: [1.0, 1.6]}
            ),
            "measured_speed": pd.DataFrame(
                {"Unnamed: 0": [0, 1], "1NB": [59.1, 59.2], "1SB": [57.0, 58.6]}
            ),
            "growth_LV": pd.DataFrame(
                {"SegmentMapped": ["S1", "S2"], 2026: [0.018, 0.025], 2027: [0.018, 0.025]}
            ),
            "growth_HV": pd.DataFrame(
                {
                    "Unnamed: 0": [0, 2],
                    "SegmentMapped": ["S1", "S2"],
                    2026: [0.022, 0.022],
                    2027: [0.022, 0.022],
                }
            ),
            "counts": pd.DataFrame(
                {
                    "Segment": ["S1", "S1"],
                    "Direction": ["SB", "NB"],
                    "Class": ["Lights", "Lights"],
                    "AADT": [77419.5, 86088.2],
                    0: [1173.4, 906.3],
                }
            ),
        }

    def test_returns_dict_of_dataframes(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            assert isinstance(result, dict)
            assert all(isinstance(df, pd.DataFrame) for df in result.values())
        finally:
            os.unlink(path)

    def test_expected_keys(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            assert set(result.keys()) == {
                "suppression",
                "measured_speed",
                "growth_LV",
                "growth_HV",
                "counts",
            }
        finally:
            os.unlink(path)

    def test_supression_sheet_renamed_and_period_column(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            assert "suppression" in result
            assert "supression" not in result
            assert result["suppression"].columns[0] == "Period"
            assert result["suppression"]["Period"].tolist() == ["Night", "AM-Peak"]
        finally:
            os.unlink(path)

    def test_measured_speed_hour_period_index(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            ms = result["measured_speed"]
            # Index should be "<hour><period>" strings; hours 0 and 1 both map to Night.
            assert ms.index.tolist() == ["0Night", "1Night"]
            assert ms.index.name == "HourPeriod"
            # Raw "Hour" column must be gone.
            assert "Hour" not in ms.columns
        finally:
            os.unlink(path)

    def test_measured_speed_non_hourly_aggregates_to_periods(self):
        # Hours 0 and 1 both map to "Night"; their speed values should be averaged.
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG_NON_HOURLY)
            ms = result["measured_speed"]
            assert ms.index.tolist() == ["Night"]
            assert ms.index.name == "Period"
            assert "Hour" not in ms.columns
            # Mean of the two rows in the sample (hours 0 and 1) for each SegDir.
            sample = self._sample_sheets()["measured_speed"]
            expected_1nb = (sample.loc[0, "1NB"] + sample.loc[1, "1NB"]) / 2
            assert ms.loc["Night", "1NB"] == pytest.approx(expected_1nb)
        finally:
            os.unlink(path)

    def test_counts_non_hourly_aggregates_to_periods(self):
        # Sample has only hour column 0, which maps to "Night".
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG_NON_HOURLY)
            counts = result["counts"]
            # Meta columns preserved; hour column replaced by period column.
            assert list(counts.columns[:4]) == ["Segment", "Direction", "Class", "AADT"]
            assert "Night" in counts.columns
            assert 0 not in counts.columns
        finally:
            os.unlink(path)

    def test_growth_hv_drops_stray_index_column(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            cols = list(result["growth_HV"].columns)
            assert not any(str(c).startswith("Unnamed") for c in cols)
            assert cols[0] == "SegmentMapped"
            # LV and HV should align to the same width after cleaning.
            assert result["growth_HV"].shape[1] == result["growth_LV"].shape[1]
        finally:
            os.unlink(path)

    def test_counts_sheet_unchanged(self):
        path = self._make_workbook(self._sample_sheets())
        try:
            result = initialize_inputs(path, SAMPLE_CONFIG)
            assert list(result["counts"].columns)[:4] == [
                "Segment",
                "Direction",
                "Class",
                "AADT",
            ]
        finally:
            os.unlink(path)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            initialize_inputs("nonexistent_inputs.xlsx", SAMPLE_CONFIG)

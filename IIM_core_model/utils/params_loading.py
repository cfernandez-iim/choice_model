import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("IIM_model")


def expand_beta_by_year(beta_initial: dict, growth: float, years: list) -> dict:
    first_year = years[0]
    base_values = beta_initial[1]
    return {
        year: (
            list(base_values)
            if year == first_year
            else [v + np.log(growth) * (year - first_year) for v in base_values]
        )
        for year in years
    }

def get_tolls(initial_toll: float, growth: float, years: list) -> dict:

    first_year = years[0]

    return {
        year: (
            initial_toll
            if year == first_year
            else first_year * (1 + growth) ** (year - first_year)
        )
        for year in years
    }

def initialize_seg_params(path: str) -> pd.DataFrame:
    logger.info(f"Loading segment params from: {path}")
    df = pd.read_excel(path, index_col=False)
    logger.debug(f"Loaded {len(df)} rows from {path}")
    return df

def initialize_inputs(path: str) -> dict:
    """Read the multi-sheet inputs workbook and return one cleaned DataFrame per sheet.

    Returns a dict keyed by a normalized sheet name:
        - ``suppression``    : suppression factors by period and year
        - ``measured_speed`` : measured speeds by hour and segment-direction
        - ``growth_LV``      : light-vehicle growth rates by segment and year
        - ``growth_HV``      : heavy-vehicle growth rates by segment and year
        - ``counts``         : hourly counts by segment, direction and class
    """
    logger.info(f"Loading inputs workbook from: {path}")
    sheets = pd.read_excel(path, sheet_name=None)

    inputs = {}
    for sheet_name, df in sheets.items():
        # Drop fully-empty "Unnamed" index columns left over from Excel exports,
        # but keep the first column when it carries real labels.
        df = _clean_inputs_sheet(sheet_name, df)
        key = "suppression" if sheet_name == "supression" else sheet_name
        inputs[key] = df
        logger.debug(f"Loaded sheet '{sheet_name}' -> '{key}' with shape {df.shape}")

    logger.info(f"Loaded {len(inputs)} input sheets: {sorted(inputs)}")
    return inputs


def _clean_inputs_sheet(sheet_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the leading column of an inputs sheet depending on its meaning."""
    first_col = df.columns[0]

    if sheet_name == "supression":
        # First column holds the time-period labels.
        return df.rename(columns={first_col: "Period"})

    if sheet_name == "measured_speed":
        # First column is the hour of day (0-23).
        return df.rename(columns={first_col: "Hour"})

    if sheet_name in ("growth_LV", "growth_HV"):
        # A stray positional index column may precede SegmentMapped; drop it.
        if str(first_col).startswith("Unnamed") and "SegmentMapped" in df.columns:
            df = df.drop(columns=[first_col])
        return df

    # counts and any other sheet: return as-is.
    return df

def process_counts(counts: pd.DataFrame, hour_to_period: dict, hourly: bool) -> dict:
    """Return a dict of {class_name: DataFrame} keyed by vehicle class.

    When hourly=True the DataFrames have hours 0-23 as columns.
    When hourly=False the DataFrames have period names as columns,
    with each cell being the mean of the hours that map to that period.
    In both cases the index is Seg/Dir (segment + direction concatenated).
    """
    counts = counts.copy()
    counts["Seg/Dir"] = counts["Segment"].astype(str) + counts["Direction"]

    hour_cols = list(range(24))
    result = {}

    for cls in counts["Class"].unique():
        df_cls = counts[counts["Class"] == cls].set_index("Seg/Dir")[hour_cols]

        if hourly:
            df_cls.columns.name = "Hour"
            result[cls] = df_cls
        else:
            df_long = df_cls.reset_index().melt(
                id_vars=["Seg/Dir"],
                value_vars=hour_cols,
                var_name="Hour",
                value_name="Volume",
            )
            df_long["Hour"] = df_long["Hour"].astype(int)
            df_long["Period"] = df_long["Hour"].map(hour_to_period)

            # preserve the period order as they first appear scanning hours 0-23
            period_order = list(dict.fromkeys(df_long["Period"]))

            df_period = (
                df_long.groupby(["Seg/Dir", "Period"], sort=False)["Volume"]
                .mean()
                .round(0)
                .reset_index()
            )
            result[cls] = df_period.pivot(
                index="Seg/Dir", columns="Period", values="Volume"
            )[period_order]

    return result


def initialize_model_df(seg_params: pd.DataFrame, inputs: dict, year: int, config: dict) -> pd.DataFrame:

    base_counts = process_counts(
        inputs['counts'], config['hour_to_period'], hourly=config['hourly']
    )

    df = pd.DataFrame()

    return df

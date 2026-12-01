import logging

import numpy as np
import pandas as pd

import sys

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
            else initial_toll * (1 + growth) ** (year - first_year)
        )
        for year in years
    }

def initialize_seg_params(path: str) -> pd.DataFrame:
    logger.info(f"Loading segment params from: {path}")
    df = pd.read_excel(path, index_col=False)
    logger.debug(f"Loaded {len(df)} rows from {path}")
    return df

def initialize_inputs(path: str, config: dict) -> dict:
    """Read the multi-sheet inputs workbook and return one cleaned DataFrame per sheet.

    Returns a dict keyed by a normalized sheet name:
        - ``suppression``    : suppression factors by period and year
        - ``measured_speed`` : measured speeds indexed by "<hour><period>" labels
                               (e.g. "0Night", "7AM-Peak"), with segment-direction columns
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
        df = _clean_inputs_sheet(sheet_name, df, config)
        key = "suppression" if sheet_name == "supression" else sheet_name
        inputs[key] = df
        logger.debug(f"Loaded sheet '{sheet_name}' -> '{key}' with shape {df.shape}")

    logger.info(f"Loaded {len(inputs)} input sheets: {sorted(inputs)}")
    return inputs


def _clean_inputs_sheet(sheet_name: str, df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Normalize the leading column of an inputs sheet depending on its meaning."""
    first_col = df.columns[0]

    if sheet_name == "supression":
        # First column holds the time-period labels.
        return df.rename(columns={first_col: "Period"})

    if sheet_name == "measured_speed":
        hour_to_period = config["hour_to_period"]
        hourly = config.get("hourly", True)
        df = df.rename(columns={first_col: "Hour"})
        if hourly:
            # One row per hour; index is "<hour><period>" (e.g. "7AM-Peak").
            df.index = df["Hour"].apply(lambda h: f"{int(h)}{hour_to_period[int(h)]}")
            df.index.name = "HourPeriod"
        else:
            # Aggregate hours that share the same period by taking the mean.
            # Index becomes the period name (e.g. "AM-Peak").
            df["Period"] = df["Hour"].apply(lambda h: hour_to_period[int(h)])
            df = df.drop(columns=["Hour"]).groupby("Period").mean()
            df.index.name = "Period"
            return df
        return df.drop(columns=["Hour"])

    if sheet_name in ("growth_LV", "growth_HV"):
        # A stray positional index column may precede SegmentMapped; drop it.
        if str(first_col).startswith("Unnamed") and "SegmentMapped" in df.columns:
            df = df.drop(columns=[first_col])
        return df

    if sheet_name == "counts":
        hourly = config.get("hourly", True)
        if not hourly:
            # Replace the 24 hour columns with period columns whose values are
            # the mean of the hours that map to each period.
            hour_to_period = config["hour_to_period"]
            hour_cols = [c for c in df.columns if isinstance(c, int) and c in hour_to_period]
            meta_cols = [c for c in df.columns if c not in hour_cols]
            # Group hour columns by period, preserving first-appearance order.
            period_groups: dict = {}
            for h in sorted(hour_cols):
                period_groups.setdefault(hour_to_period[h], []).append(h)
            period_order = list(dict.fromkeys(hour_to_period[h] for h in sorted(hour_cols)))
            period_df = pd.DataFrame(
                {p: df[hs].mean(axis=1).round(0) for p, hs in period_groups.items()},
            )[period_order]
            return pd.concat([df[meta_cols], period_df], axis=1)
        return df

    # Any other sheet: return as-is.
    return df

def process_counts(counts: pd.DataFrame, hour_to_period: dict, hourly: bool) -> dict:
    """Return a dict of {class_name: DataFrame} keyed by vehicle class.

    When hourly=True the DataFrames have hours 0-23 as columns.
    When hourly=False the DataFrames have period names as columns,
    with each cell being the mean of the hours that map to that period.
    In both cases the index is Seg/Dir (segment + direction concatenated).
    """
    counts = counts.copy()
    seg_num = counts["Segment"].astype(str).str.extract(r"(\d+)", expand=False)
    counts["Seg/Dir"] = seg_num + counts["Direction"]

    hour_cols = list(range(24))
    period_vals = set(hour_to_period.values())
    result = {}

    for cls in counts["Class"].unique():
        df_cls = counts[counts["Class"] == cls].set_index("Seg/Dir")
        available_hours = [c for c in hour_cols if c in df_cls.columns]

        if available_hours:
            # Raw hourly data — select only the hour columns.
            df_cls = df_cls[available_hours]
            if hourly:
                df_cls.columns.name = "Hour"
                result[cls] = df_cls
            else:
                df_long = df_cls.reset_index().melt(
                    id_vars=["Seg/Dir"],
                    value_vars=available_hours,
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
        else:
            # Counts were already aggregated to period columns by initialize_inputs.
            period_order = list(dict.fromkeys(hour_to_period.values()))
            available_periods = [p for p in period_order if p in df_cls.columns]
            result[cls] = df_cls[available_periods]

    return result

def process_growths(inputs: dict, vehicle_class: str, config: dict):

    # This functions gets the values of the growths and the induction configuration to generate the growth matrices to be used

    growths = inputs[f'growth_{vehicle_class}'].copy()

    induction = config[f'induction_{vehicle_class}']

    growths.iloc[:, 1:] =  growths.iloc[:, 1:] + 1

    for year, induction_val in induction.items():

        growths.loc[:, year] *= induction_val

    return growths

def generate_df(seg_params: pd.DataFrame, inputs: dict, years: list, config: dict, hourly: bool) -> pd.DataFrame:

    hour_to_period = config['hour_to_period']

    if hourly:

        # --- period_template: (period, hours/day, is_peak, 4periods_tag) ---
        period_hours: dict = {}

        for hour, period in hour_to_period.items():

            period_hours[str(hour) + period] = 1

    else:

        # --- period_template: (period, hours/day, is_peak, 4periods_tag) ---
        period_hours: dict = {}
        for hour in range(24):
            p = hour_to_period[hour]
            period_hours[p] = period_hours.get(p, 0) + 1

    def _tag(p: str) -> str:
        if p.startswith("AM"):
            return "AM"
        if p == "MD":
            return "MD"
        if p.startswith("PM"):
            return "PM"
        return "NT"

    period_template = [
        (p, hrs, "Peak" in p, _tag(p))
        for p, hrs in period_hours.items()
    ]

    # --- projected_long_by_class: base-year period counts per class ---
    period_counts = process_counts(inputs['counts'], hour_to_period, hourly=hourly)

    projected_long_by_class: dict = {}
    for cls_name, df_cls in period_counts.items():
        df_long = (
            df_cls.reset_index()
            .melt(id_vars=["Seg/Dir"], var_name="Period", value_name=f"AADT {cls_name}")
            .rename(columns={"Seg/Dir": "SegDir"})
        )
        if hourly:
            # When hourly=True the melt var_name is the raw integer hour (0-23).
            # Convert to the same "<hour><period>" format used in first_model_df
            # so the subsequent merge on ["SegDir", "Period"] aligns correctly.
            df_long["Period"] = df_long["Period"].apply(
                lambda h: f"{int(h)}{hour_to_period[int(h)]}"
            )
        projected_long_by_class[cls_name] = df_long

    # --- base_growth_df from LV growth (applied uniformly to all classes) ---
    # Copy to avoid in-place mutation of inputs by process_growths
    inputs_lv = {**inputs, 'growth_LV': inputs['growth_LV'].copy()}
    base_growth_df = process_growths(inputs_lv, 'LV', config)

    # --- seg_params: set SegDir as index if not already ---
    sp = seg_params.copy()
    if not pd.api.types.is_string_dtype(sp.index):
        sp = sp.set_index(sp.columns[0])

    # --- build row template ---
    rows = []
    for year in years:
        for seg in sp.index:
            seg_data = sp.loc[seg]
            seg_numeric = ''.join(filter(str.isdigit, str(seg)))
            direction = str(seg)[len(seg_numeric):]
            for p, hrs, peak, tag in period_template:
                rows.append({
                    "Year": year,
                    "SegDir": seg,
                    "Segment": seg_numeric,
                    "Direction": direction,
                    "Period": p,
                    "Hours/Day": hrs,
                    "Peak": peak,
                    "4Periods": tag,
                    "Length": seg_data["Length"],
                    "Speed GP": seg_data["Speed_GP"],
                    "Capacity GP": seg_data["CapPerLane_GP"] * seg_data["Lanes_GP"],
                    "Alpha GP": seg_data["Alpha_GP"],
                    "Beta GP": seg_data["Beta_GP"],
                    "Speed ML": seg_data["Speed_ML"],
                    "Capacity ML": seg_data["CapPerLane_ML"] * seg_data["Lanes_ML"],
                    "Alpha ML": seg_data["Alpha_ML"],
                    "Beta ML": seg_data["Beta_ML"],
                    "MinToll": config.get('min_toll', 0.5),
                    "MinCapture": 0.1,
                })

    first_model_df = pd.DataFrame(rows)

    # --- merge base-year AADT for all classes ---
    for cls_name, df_proj in projected_long_by_class.items():
        first_model_df = first_model_df.merge(
            df_proj[["SegDir", "Period", f"AADT {cls_name}"]],
            on=["SegDir", "Period"],
            how="left",
        )

    # --- reshape growths to long format ---
    growths_long = base_growth_df.melt(
        id_vars="SegmentMapped",
        var_name="Year",
        value_name="AnnualGrowth",
    ).copy()
    growths_long["Year"] = growths_long["Year"].astype(int)

    # cumulative growth factor from base year (cumprod over model years per segment)
    growths_long = growths_long.sort_values(["SegmentMapped", "Year"])
    growths_long["GrowthFactor"] = (
        growths_long["AnnualGrowth"]
        .groupby(growths_long["SegmentMapped"])
        .cumprod()
    )

    # --- attach SegmentMapped and merge growth factor ---
    fm = first_model_df.copy()
    fm["Year"] = fm["Year"].astype(int)
    fm["Segment"] = fm["Segment"].astype(str).str.replace(r"^S", "", regex=True)
    fm["SegmentMapped"] = "S" + fm["Segment"].astype(str)

    fm = fm.merge(
        growths_long[["SegmentMapped", "Year", "GrowthFactor"]],
        on=["SegmentMapped", "Year"],
        how="left",
    )
    fm["GrowthFactor"] = fm["GrowthFactor"].fillna(1.0)

    # --- apply growth factor to all AADT columns ---
    for cls_name in projected_long_by_class.keys():
        col = f"AADT {cls_name}"
        if col in fm.columns:
            fm[col] = (fm[col].fillna(0) * fm["GrowthFactor"]).round(1)

    fm = fm.drop(columns=["SegmentMapped"])

    return fm

def _load_pce_adjustment(config: dict):
    """Load the Period x SegDir PCE-factor table written by cf_and_pcef.compute_pce_factor
    (config['pce_factor_file']). Falls back to a no-op factor of 1.0 if generate_cf_pcef
    hasn't produced it yet, so callers don't need to run steps in a strict order.
    """
    try:
        pce_adj = pd.read_csv(config['pce_factor_file'], index_col=0)
    except FileNotFoundError:
        logger.warning(
            "PCE factor file not found at %s (run generate_cf_pcef first) -- "
            "defaulting to a PCE adjustment of 1.0 for all periods/segments.",
            config['pce_factor_file'],
        )
        return lambda period, segdir: 1.0

    pce_adj.columns = pce_adj.columns.astype(str)
    return lambda period, segdir: pce_adj.loc[period, str(segdir)]


def pre_processing_vals(df: pd.DataFrame, seg_params: pd.DataFrame, inputs: dict, years: list, config: dict) -> pd.DataFrame:
    """Fill in the columns the toll optimizer (processing_functions.optimize_toll) needs
    beyond what generate_df/initialize_model_df already provide: capacity/capture
    calibration by year, VOT betas, PCE-adjusted volumes, suppressed demand, and
    in-scope vehicle counts.

    Must run after generate_cf_pcef (it reads the PCE-factor CSV that step writes) and
    after initialize_model_df (it expects "Capacity GP/ML", "TotalLights..HeavyB" etc.
    to already exist on `df`).
    """
    df = df.copy()

    sp = seg_params.copy()
    if not pd.api.types.is_string_dtype(sp.index):
        sp = sp.set_index(sp.columns[0])

    # --- year-indexed calibration values, matched positionally to `years` ---
    ml_increase_by_year = dict(zip(years, config['ml_cap_increase']))
    gpl_increase_by_year = dict(zip(years, config['gpl_cap_increase']))
    max_vc_by_year = dict(zip(years, config['max_VC']))
    hov_by_year = dict(zip(years, config['hov_percentage']))

    df["ML Increase"] = df["Year"].map(ml_increase_by_year)
    # NOTE: GPL Increase is only loaded here, not yet applied to "Capacity GP" --
    # the notebook multiplies it by a per-segment "cap_adj" capacity-factor table
    # that isn't wired into this repo yet.
    df["GPL Increase"] = df["Year"].map(gpl_increase_by_year)
    df["Max VC"] = df["Year"].map(max_vc_by_year)

    # --- Capacity ML scaled by the year's ML lane/capacity increase ---
    df["Capacity ML"] = df["Capacity ML"] * df["ML Increase"]

    # --- MaxCapture / MinCapture ---
    # NOTE: "(Segment != '9') | (Segment != '10')" is always true (a segment can't
    # equal both at once), so this always takes the first branch as written in the
    # source notebook -- ported as-is rather than "fixed", to match its behavior.
    capture_factor_default = config['capture_factor_default']
    capture_factor_low = config['capture_factor_low']
    df["Capture factor"] = df.apply(
        lambda row: capture_factor_default if (row["Segment"] != '9') | (row["Segment"] != '10') else capture_factor_low,
        axis=1,
    )

    cap_numerator = config['max_capture_cap_numerator']
    df["MaxCapture"] = df.apply(
        lambda row: min(
            row["Capacity ML"] / (row["Capacity ML"] + sp.loc[row["SegDir"], "Cap_GP"]) / (sp.loc[row["SegDir"], "Inscope"] * row["Capture factor"]),
            cap_numerator / sp.loc[row["SegDir"], "Inscope"],
        ),
        axis=1,
    )
    df["MaxCapture"] = df.apply(
        lambda row: (
            config['night_max_capture_numerator'] / sp.loc[row["SegDir"], "Inscope"]
            if row["Period"] == "Night" else row["MaxCapture"]
        ),
        axis=1,
    )
    df["MinCapture"] = df.apply(
        lambda row: config['night_min_capture'] if row["Period"] == "Night" else row["MinCapture"],
        axis=1,
    )

    # --- B1 (VOT mu, grows with vot_growth) / B2 (VOT std dev, constant per period) ---
    beta_template = config['beta_template']
    period_order = beta_template['Period']
    beta_by_year = expand_beta_by_year(beta_template, config['vot_growth'], years)
    b2_by_period = dict(zip(period_order, beta_template[2]))

    df["B1"] = df.apply(lambda row: beta_by_year[row["Year"]][period_order.index(row["4Periods"])], axis=1)
    df["B2"] = df["4Periods"].map(b2_by_period)

    # --- per-class toll multipliers (Heavy A pays more during peak periods) ---
    peak_mask_periods = df["Period"].isin(["AM-Peak", "PM-Peak"])
    df["Medium A Mult Toll"] = config['toll_mult_medium_a']
    df["Medium B Mult Toll"] = config['toll_mult_medium_b']
    df["Heavy A Mult Toll"] = np.where(
        peak_mask_periods, config['toll_mult_heavy_a_peak'], config['toll_mult_heavy_a_offpeak']
    )

    # --- Total* volumes adjusted by the measured-speed-implied PCE factor ---
    pce_adj = _load_pce_adjustment(config)
    class_cols = ["TotalLights", "TotalMediumA", "TotalMediumB", "TotalHeavyA", "TotalHeavyB"]
    for col in class_cols:
        df[col] = df.apply(lambda row: row[col] * pce_adj(row["Period"], row["SegDir"]), axis=1)

    df["TotalVeh"] = df[class_cols].sum(axis=1)

    pm = config['pce_multipliers']
    df["Corridor PCE pre-fix"] = (
        df["TotalLights"] * pm['LV']
        + df["TotalMediumA"] * pm['MVA']
        + df["TotalMediumB"] * pm['MVB']
        + df["TotalHeavyA"] * pm['HVA']
        + df["TotalHeavyB"] * pm['HVB']
    )

    # --- suppress demand above the measured suppression ratio for that period/year ---
    suppression = inputs['suppression'].set_index('Period')

    def _suppression_ratio_ref(period, year):
        for key in (year, str(year)):
            if key in suppression.columns:
                return suppression.loc[period, key]
        raise KeyError(f"No suppression data for year {year!r}")

    df["Suppressed ratio ref"] = df.apply(lambda row: _suppression_ratio_ref(row["Period"], row["Year"]), axis=1)
    df["Suppressed ratio"] = df["Corridor PCE pre-fix"] / df["Capacity GP"]
    df["Corridor PCE"] = df.apply(
        lambda row: (
            row["Suppressed ratio ref"] * row["Capacity GP"]
            if row["Suppressed ratio"] >= row["Suppressed ratio ref"] else row["Corridor PCE pre-fix"]
        ),
        axis=1,
    )
    df["Highway V/C"] = df["Corridor PCE"] / df["Capacity GP"]

    late_cap = config['late_capture_cap']
    df["MaxCapture"] = df.apply(
        lambda row: (
            min(row["Highway V/C"] * late_cap['vc_slope'] + late_cap['vc_intercept'], row["MaxCapture"])
            if row["Year"] in late_cap['years'] else row["MaxCapture"]
        ),
        axis=1,
    )

    df["Suppressed Demand"] = df["Corridor PCE pre-fix"] - df["Corridor PCE"]
    df["PCE ratio"] = (df["Corridor PCE"] / df["Corridor PCE pre-fix"]).clip(upper=1)

    for col in class_cols:
        df[col] = df[col] * df["PCE ratio"]

    peak_mask = df["Period"].isin(["AM-Peak", "PM-Peak"])
    for col in class_cols:
        df.loc[peak_mask, col] *= config['peak_factor']

    # --- per-mile reliability bonus by period, scaled up for later model years ---
    # NOTE: same always-true segment condition as "Capture factor" above; ported as-is.
    df["BonusPeak"] = df.apply(
        lambda row: config['bonus_peak_base'] if (row["Segment"] != '9') | (row["Segment"] != '10') else config['bonus_peak_low'],
        axis=1,
    )
    df["BonusOffPeak"] = df.apply(
        lambda row: config['bonus_offpeak_base'] if (row["Segment"] != '9') | (row["Segment"] != '10') else config['bonus_offpeak_low'],
        axis=1,
    )

    def _bonus_year_multiplier(year):
        mult = 1.0
        if 2050 in years and years.index(year) >= years.index(2050):
            mult *= config['bonus_year_multiplier_2050_plus']
        if 2040 in years and years.index(year) == years.index(2040):
            mult *= config['bonus_year_multiplier_2040']
        return mult

    bonus_year_mult = df["Year"].map(_bonus_year_multiplier)
    df["BonusPeak"] = df["BonusPeak"] * bonus_year_mult
    df["BonusOffPeak"] = df["BonusOffPeak"] * bonus_year_mult

    df["TotalVeh"] = df[class_cols].sum(axis=1)

    df["HOV3"] = df.apply(lambda row: row["TotalLights"] * hov_by_year[row["Year"]], axis=1)

    df["InScopeLights"] = df.apply(lambda row: (row["TotalLights"] - row["HOV3"]) * sp.loc[row["SegDir"], "Inscope"], axis=1)
    df["InScopeMediumA"] = df.apply(lambda row: row["TotalMediumA"] * sp.loc[row["SegDir"], "Inscope"], axis=1)
    df["InScopeMediumB"] = df.apply(lambda row: row["TotalMediumB"] * sp.loc[row["SegDir"], "Inscope"], axis=1)
    df["InScopeHeavyA"] = df.apply(lambda row: row["TotalHeavyA"] * sp.loc[row["SegDir"], "Inscope"], axis=1)
    df["InScopeHeavyB"] = df.apply(lambda row: row["TotalHeavyB"] * sp.loc[row["SegDir"], "Inscope"], axis=1)
    df["InScopeVeh"] = df.apply(lambda row: row["TotalVeh"] * sp.loc[row["SegDir"], "Inscope"], axis=1)

    return df

def initialize_model_df(seg_params: pd.DataFrame, inputs: dict, years: list, config: dict, hourly: bool) -> pd.DataFrame:
    
    df = generate_df(seg_params, inputs, years, config, hourly)

    soft_cap = get_tolls(config['soft_cap'], config['cap_growth'], years)

    hard_cap = get_tolls(config['hard_cap'], config['cap_growth'], years)

    df["MaxToll"] = df["Year"].map(hard_cap)

    df["Soft Cap"] = df["Year"].map(soft_cap)

    # 2. Compute TotalLights
    df["TotalLights"] = df["AADT Lights"] 

    df["TotalMediumA"] = df["AADT Medium A"]

    df["TotalMediumB"] = df["AADT Medium B"]

    df["TotalHeavyA"] = df["AADT Heavy A"]

    df["TotalHeavyB"] = df["AADT Heavy B"]

    return df


import logging

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, NonlinearConstraint, minimize
from scipy.stats import lognorm

logger = logging.getLogger("IIM_model")

_SOLVER_OPTIONS = {
    "verbose": 0,
    "maxiter": 10_000,
    "gtol": 1e-6,
    "xtol": 1e-6,
    "barrier_tol": 1e-6,
    "initial_tr_radius": 1.0,
    "initial_constr_penalty": 1.0,
    "sparse_jacobian": True,
}

# check_pce re-solves get_capture with looser tolerances while it steps the toll down.
_SOLVER_OPTIONS_LOOSE = {**_SOLVER_OPTIONS, "gtol": 1e-4, "xtol": 1e-4, "barrier_tol": 1e-4}


def get_vot(seg_params, row, config):
    m = _vot_metrics(
        row["CaptureRateLights"], row["CaptureRateMediumA"], row["CaptureRateMediumB"], row["CaptureRateHeavyA"],
        row["TollLights"], seg_params, row, config,
    )

    return pd.Series(
        [m["vot_lights"], m["vot_medium_a"], m["vot_medium_b"], m["vot_heavy_a"],
         m["speed_gp"], m["speed_ml"], m["bonus_seg"], m["time_ml"], m["time_gp"], m["time_savings"], m["bonus_rel"]],
        index=["VOT Lights", "VOT MediumA", "VOT MediumB", "VOT HeavyA", "Speed GP", "Speed ML", "Bonus Seg", "Time ML", "Time GP", "Time Savings", "BonusRel"],
    )

def get_pce(row):
    pass

def _vot_metrics(capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights, seg_params, row, config):
    """Shared physics behind get_vot/get_capture/objective_integrated/make_constraint:
    given a candidate set of capture rates and the Lights toll, derive GP/ML speeds,
    the reliability/bonus adjustment, the resulting VOT thresholds, and the capture
    rate each class's VOT distribution implies at that toll. There must be exactly one
    implementation of this formula -- the optimizer's solved capture rates are only
    correct if get_vot reports them with the same formula used to solve for them.
    """
    toll_medium_a = toll_lights * row['Medium A Mult Toll']
    toll_medium_b = toll_lights * row['Medium B Mult Toll']
    toll_heavy_a = toll_lights * row['Heavy A Mult Toll']

    ml_pce = (
        row["InScopeLights"] * config['pce_multipliers']['LV'] * capture_lights +
        row["InScopeMediumA"] * config['pce_multipliers']['MVA'] * capture_medium_a +
        row["InScopeMediumB"] * config['pce_multipliers']['MVB'] * capture_medium_b +
        row["InScopeHeavyA"] * config['pce_multipliers']['HVA'] * capture_heavy_a
    )

    gp_pce = np.min(np.array([row["Corridor PCE"] - ml_pce, row["Max VC"] * seg_params['Cap_GP'][row['SegDir']]]))

    speed_ml = row["Speed ML"] / (1 + row["Alpha ML"] * (((ml_pce + row["HOV3"]) / row["Capacity ML"]) ** row["Beta ML"]))
    time_ml = 60 * row["Length"] / speed_ml

    speed_gp = row["Speed GP"] / (1 + row["Alpha GP"] * ((gp_pce / row["Capacity GP"]) ** row["Beta GP"]))
    time_gp = 60 * row["Length"] / speed_gp

    time_savings = time_ml - time_gp

    gp_vc = gp_pce / row["Capacity GP"]
    ml_vc = (ml_pce + row["HOV3"]) / row["Capacity ML"]

    bonus_rel = 0.7 * 60 * row["Length"] * ((1 / speed_gp) - (1 / row["Speed GP"]))
    bonus_aux = row["BonusPeak"] if row["Period"] in ("AM-Peak", "PM-Peak") else row["BonusOffPeak"]
    bonus_per_mile = config['bonus_per_mile'].get(row["Period"], 0)
    bonus_seg = (bonus_per_mile + (bonus_aux if gp_vc > 0.3 else 0) * (gp_vc - ml_vc)) * row["Length"]

    if speed_gp > speed_ml:
        bonus_seg = 0
        bonus_rel = 0

    etc = 1 - config['ETC_discount']
    denom = time_savings - bonus_seg - bonus_rel
    vot_lights = -60 * etc * row["Length"] * toll_lights / denom
    vot_medium_a = -60 * etc * row["Length"] * toll_medium_a / denom
    vot_medium_b = -60 * etc * row["Length"] * toll_medium_b / denom
    vot_heavy_a = -60 * etc * row["Length"] * toll_heavy_a / denom

    if vot_lights > 0:
        calc_lights, calc_medium_a, calc_medium_b, calc_heavy_a = _implied_capture_rates(
            vot_lights, vot_medium_a, vot_medium_b, vot_heavy_a, row, config
        )
    else:
        calc_lights = calc_medium_a = calc_medium_b = calc_heavy_a = 0

    return {
        "speed_gp": speed_gp, "speed_ml": speed_ml,
        "time_gp": time_gp, "time_ml": time_ml, "time_savings": time_savings,
        "bonus_seg": bonus_seg, "bonus_rel": bonus_rel,
        "vot_lights": vot_lights, "vot_medium_a": vot_medium_a, "vot_medium_b": vot_medium_b, "vot_heavy_a": vot_heavy_a,
        "calc_lights": calc_lights, "calc_medium_a": calc_medium_a, "calc_medium_b": calc_medium_b, "calc_heavy_a": calc_heavy_a,
    }


def _implied_capture_rates(vot_lights, vot_medium_a, vot_medium_b, vot_heavy_a, row, config):
    """Capture rate implied for each class by its lognormal value-of-time distribution."""
    mu = row["B1"]
    std_dev = row["B2"]

    dist_lights = lognorm(s=std_dev, scale=np.exp(mu))
    dist_medium_a = lognorm(s=std_dev, scale=np.exp(mu) * config['vot_multipliers']['MVA'])
    dist_medium_b = lognorm(s=std_dev, scale=np.exp(mu) * config['vot_multipliers']['MVB'])
    dist_heavy_a = lognorm(s=std_dev, scale=np.exp(mu) * config['vot_multipliers']['HVA'])

    return (
        1 - dist_lights.cdf(vot_lights),
        1 - dist_medium_a.cdf(vot_medium_a),
        1 - dist_medium_b.cdf(vot_medium_b),
        1 - dist_heavy_a.cdf(vot_heavy_a),
    )


def get_capture(x, toll, seg_params, row, config, M):
    """Objective used to solve capture rates for a fixed toll: RMS convergence error
    between the assumed capture rates `x` and the rates implied by the lognormal VOT
    distribution at that toll. `M` is accepted only for call-signature parity with
    objective_integrated -- it is not used here.
    """
    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = x

    m = _vot_metrics(
        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll, seg_params, row, config
    )

    convergence = np.array([
        m["calc_lights"] - capture_lights,
        m["calc_medium_a"] - capture_medium_a,
        m["calc_medium_b"] - capture_medium_b,
        m["calc_heavy_a"] - capture_heavy_a,
    ])

    obj = np.sqrt(np.sum(convergence ** 2)) / 2

    return np.nan_to_num(obj, nan=1e9, posinf=1e9, neginf=-1e9)


def objective_integrated(x, seg_params, row, config, M):
    """Objective used to jointly solve capture rates and the base toll (non-Night
    periods): maximize toll revenue from captured vehicles. Once the toll climbs above
    MaxToll (for years other than the first two model years), a step premium is added
    to the per-vehicle share. Capture-rate convergence and the GP/ML speed ordering are
    NOT penalized here -- they're enforced as hard constraints, see
    objective_integrated_constraints.
    """
    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights = x

    m = _vot_metrics(
        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights, seg_params, row, config
    )

    if row["Year"] not in (2025, 2032):
        share_coef = (
            0.1 * max(0, toll_lights - 2 * row["MaxToll"])
            + 0.25 * max(0, min(toll_lights - 1.5 * row["MaxToll"], 0.5 * row["MaxToll"]))
            + 0.5 * max(0, min(toll_lights - row["MaxToll"], 0.5 * row["MaxToll"]))
        )
    else:
        share_coef = 0

    toll_base = min(toll_lights, row["MaxToll"])
    share_lights = toll_base + share_coef
    share_medium_a = share_lights * row['Medium A Mult Toll']
    share_medium_b = share_lights * row['Medium B Mult Toll']
    share_heavy_a = share_lights * row['Heavy A Mult Toll']

    obj = (
        - share_lights * m["calc_lights"] * row["Length"] * row["InScopeLights"]
        - share_medium_a * m["calc_medium_a"] * row["Length"] * row["InScopeMediumA"]
        - share_medium_b * m["calc_medium_b"] * row["Length"] * row["InScopeMediumB"]
        - share_heavy_a * m["calc_heavy_a"] * row["Length"] * row["InScopeHeavyA"]
    )

    return np.nan_to_num(obj, nan=1e9, posinf=1e9, neginf=1e9)


def objective_integrated_constraints(x, seg_params, row, config):
    """Equality-constrains each class's capture rate to match what its VOT
    distribution implies at the candidate toll, and keeps the managed lane at least as
    fast as the general-purpose lanes (speed_gap >= 0), replacing the old M-scaled
    penalty approach with proper optimizer constraints.
    """
    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights = x

    m = _vot_metrics(
        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights, seg_params, row, config
    )

    convergence_lights = m["calc_lights"] - capture_lights
    convergence_medium_a = m["calc_medium_a"] - capture_medium_a
    convergence_medium_b = m["calc_medium_b"] - capture_medium_b
    convergence_heavy_a = m["calc_heavy_a"] - capture_heavy_a
    speed_gap = m["speed_ml"] - m["speed_gp"]

    return np.nan_to_num(
        [convergence_lights, convergence_medium_a, convergence_medium_b, convergence_heavy_a, speed_gap],
        nan=0.0, posinf=1e9, neginf=-1e9,
    )


def make_constraint(row, toll, seg_params, config):
    """Upper bound for the toll search range: a relaxed cap when the managed lane is
    already congested (low speed or high density) at the given toll, otherwise the
    configured soft cap.
    """
    M = 10_000_000

    capture_first_guess = row["MaxCapture"]
    bounds = Bounds(lb=[row["MinCapture"]] * 4, ub=[row["MaxCapture"]] * 4)
    x0 = [capture_first_guess * 0.5] * 4

    result = minimize(
        get_capture,
        x0,
        method='trust-constr',
        args=(toll, seg_params, row, config, M),
        bounds=bounds,
        options=_SOLVER_OPTIONS,
    )

    if not result.success:
        capture_lights = capture_medium_a = capture_medium_b = capture_heavy_a = row["MaxCapture"]
    else:
        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = result.x

    inscope_fraction = seg_params.loc[row["SegDir"], 'Inscope']
    ml_pce = inscope_fraction * (
        row["TotalLights"] * config['pce_multipliers']['LV'] * capture_lights +
        row["TotalMediumA"] * config['pce_multipliers']['MVA'] * capture_medium_a +
        row["TotalMediumB"] * config['pce_multipliers']['MVB'] * capture_medium_b +
        row["TotalHeavyA"] * config['pce_multipliers']['HVA'] * capture_heavy_a
    )

    speed_ml = row["Speed ML"] / (1 + row["Alpha ML"] * (((ml_pce + row["HOV3"]) / row["Capacity ML"]) ** row["Beta ML"]))
    speed_ml = np.nan_to_num(speed_ml, nan=1e6, posinf=1e6, neginf=-1e6)

    if (speed_ml < 55) or (ml_pce / seg_params.loc[row["SegDir"], 'Lanes_ML'] > 1500):
        limit = row["MaxToll"] * 2
    else:
        limit = row["Soft Cap"]

    return limit


def check_pce(row, x, max_capture, seg_params, config):
    """Post-optimization safety valve: if the managed lane ends up carrying very
    little PCE volume while the toll is still above the floor (0.8), step the toll
    down by 0.02 and re-solve capture rates, repeating until the lane fills up or the
    toll floor is hit.
    """
    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights = x

    ml_pce = (
        row["InScopeLights"] * config['pce_multipliers']['LV'] * capture_lights +
        row["InScopeMediumA"] * config['pce_multipliers']['MVA'] * capture_medium_a +
        row["InScopeMediumB"] * config['pce_multipliers']['MVB'] * capture_medium_b +
        row["InScopeHeavyA"] * config['pce_multipliers']['HVA'] * capture_heavy_a
    )

    M = 10_000_000

    while ml_pce < 1000 and toll_lights > 0.8:
        toll_lights -= 0.02
        if toll_lights < 0.8:
            toll_lights = 0.8

        capture_first_guess = max_capture
        bounds = Bounds(lb=[row["MinCapture"]] * 4, ub=[max_capture] * 4)
        x0 = [capture_first_guess * 0.5] * 4

        result = minimize(
            get_capture, x0, method="trust-constr",
            args=(toll_lights, seg_params, row, config, M), bounds=bounds, options=_SOLVER_OPTIONS_LOOSE,
        )

        if not result.success:
            capture_lights = capture_medium_a = capture_medium_b = capture_heavy_a = row["MinCapture"]
        else:
            capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = result.x

        ml_pce = (
            row["InScopeLights"] * config['pce_multipliers']['LV'] * capture_lights +
            row["InScopeMediumA"] * config['pce_multipliers']['MVA'] * capture_medium_a +
            row["InScopeMediumB"] * config['pce_multipliers']['MVB'] * capture_medium_b +
            row["InScopeHeavyA"] * config['pce_multipliers']['HVA'] * capture_heavy_a
        )

    return capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights


def optimize_row_integrated(row, config, seg_params, prev):
    """Solve capture rates (and, outside the Night period, the base toll) for one
    (Period, SegDir, Year) row.

    `prev` carries the previously solved row for the SAME (Period, SegDir) corridor
    at the closest earlier year (or None for that corridor's first year). The caller
    (`optimize_toll`) walks each corridor in year order and passes this in directly,
    so this function never needs to search the model dataframe for it -- that
    per-row full-dataframe scan (against the old `first_model_df` global) is what
    made the original implementation effectively quadratic in the number of rows.
    """
    M = 10_000_000

    capture_first_guess = row["MaxCapture"]

    if prev is None:
        cap_constraint = make_constraint(row, row["Soft Cap"], seg_params, config)
        min_toll = row["MinToll"]
        max_capture = row["MaxCapture"]
    else:
        toll_aux = prev["TollLights"]
        capture_aux = prev["CaptureLights"]
        highway_aux = prev["Corridor PCE"]

        max_capture = min((1 - highway_aux * (1 - capture_aux) / row["Corridor PCE"]) * 0.98, row["MaxCapture"])
        min_toll = toll_aux

        cap_constraint = (
            make_constraint(row, row["Soft Cap"], seg_params, config)
            if toll_aux <= row["Soft Cap"]
            else row["MaxToll"] * 2
        )

    if row["Period"] == "Night":
        toll = row["MinToll"]

        bounds = Bounds(lb=[row["MinCapture"]] * 4, ub=[max_capture] * 4)
        x0 = [capture_first_guess * 0.5] * 4

        result = minimize(
            get_capture, x0, method="trust-constr",
            args=(toll, seg_params, row, config, M), bounds=bounds, options=_SOLVER_OPTIONS,
        )

        x_opt = np.minimum(bounds.ub, np.maximum(bounds.lb, result.x))
        if not result.success:
            logger.warning(
                "Night capture optimization did not converge for %s/%s/%s: %s",
                row["SegDir"], row["Period"], row["Year"], x_opt,
            )

        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = x_opt

    else:
        bounds = Bounds(
            lb=[row["MinCapture"], row["MinCapture"], row["MinCapture"], row["MinCapture"], min_toll],
            ub=[max_capture, max_capture, max_capture, max_capture, cap_constraint],
        )
        x0 = [
            capture_first_guess * 0.5, capture_first_guess * 0.5,
            capture_first_guess * 0.5, capture_first_guess * 0.5,
            (cap_constraint + min_toll) / 2,
        ]

        nlc = NonlinearConstraint(
            lambda x: objective_integrated_constraints(x, seg_params, row, config),
            lb=[0, 0, 0, 0, 0],
            ub=[0, 0, 0, 0, np.inf],
        )

        result = minimize(
            objective_integrated, x0, method="trust-constr",
            args=(seg_params, row, config, M), bounds=bounds, constraints=[nlc], options=_SOLVER_OPTIONS,
        )

        if not result.success:
            x0_retry = np.clip(result.x, bounds.lb, bounds.ub)
            result = minimize(
                objective_integrated, x0_retry, method="trust-constr",
                args=(seg_params, row, config, M), bounds=bounds, constraints=[nlc], options={"maxiter": 200_000},
            )

        x_opt = np.minimum(bounds.ub, np.maximum(bounds.lb, result.x))
        if not result.success:
            logger.warning(
                "Toll optimization did not converge for %s/%s/%s: %s",
                row["SegDir"], row["Period"], row["Year"], x_opt,
            )

        capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll = check_pce(
            row, x_opt, max_capture, seg_params, config
        )

    return capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll


def optimize_toll(df: pd.DataFrame, config: dict, seg_params: pd.DataFrame) -> pd.DataFrame:
    """Solve capture rates and tolls for every (Period, SegDir, Year) row, then layer
    on every reporting column the notebook computes downstream of that solve (revenue
    sharing, VOT/reliability, managed-lane vs. general-purpose-lane volumes, corridor
    totals, revenue and transaction counts) so the result is ready for
    generate_pivot/generate_revenue_stream.

    Rows are grouped by corridor (Period, SegDir) and walked in Year order so each
    row can reuse the previously solved year's result for the SAME corridor (see
    optimize_row_integrated) instead of re-scanning the whole dataframe every call.
    """
    df = df.copy()

    result_cols = [
        "CaptureRateLights", "CaptureRateMediumA", "CaptureRateMediumB", "CaptureRateHeavyA",
        "TollLights", "TollMediumA", "TollMediumB", "TollHeavyA", "TollHeavyB",
    ]
    for col in result_cols:
        df[col] = np.nan

    heavy_b_toll_mult = config['toll_mult_heavy_b']

    indices = []
    rows_out = []

    for _key, group in df.sort_values("Year").groupby(["Period", "SegDir"], sort=False):
        prev = None
        for idx, row in group.iterrows():
            capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll = optimize_row_integrated(
                row, config, seg_params, prev
            )

            indices.append(idx)
            rows_out.append([
                capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a,
                toll, toll * row['Medium A Mult Toll'], toll * row['Medium B Mult Toll'],
                toll * row['Heavy A Mult Toll'], toll * heavy_b_toll_mult,
            ])

            prev = {
                "TollLights": toll,
                "CaptureLights": capture_lights,
                "Corridor PCE": row["Corridor PCE"],
            }

    df.loc[indices, result_cols] = rows_out

    df = compute_reporting_metrics(df, seg_params, config)

    return df


def get_share(row):
    """Split the per-vehicle toll above MaxToll into developer/TDOT revenue bands
    (2x/3x/4x MaxToll), the same step function objective_integrated uses internally
    to price toll increments above the cap.
    """
    base_toll = row["TollLights"]

    share4x = max(0, base_toll - 2 * row["MaxToll"])
    share3x = max(0, min(base_toll - 1.5 * row["MaxToll"], 0.5 * row["MaxToll"]))
    share2x = max(0, min(base_toll - row["MaxToll"], 0.5 * row["MaxToll"]))

    dev_share = 0.1 * share4x + 0.25 * share3x + 0.5 * share2x
    dev_share2x = 0.5 * share2x
    dev_share3x = 0.25 * share3x
    dev_share4x = 0.1 * share4x

    tdot_share = 0.9 * share4x + 0.75 * share3x + 0.5 * share2x
    tdot_share2x = 0.5 * share2x
    tdot_share3x = 0.75 * share3x
    tdot_share4x = 0.9 * share4x

    if row["TollLights"] > row["MaxToll"]:
        base_toll = row["MaxToll"]

    return pd.Series(
        [base_toll, dev_share, tdot_share, dev_share2x, dev_share3x, dev_share4x, tdot_share2x, tdot_share3x, tdot_share4x],
        index=["baseToll", "devTollShare", "tdotTollShare", "devTollShare2x", "devTollShare3x", "devTollShare4x", "tdotTollShare2x", "tdotTollShare3x", "tdotTollShare4x"],
    )


def compute_reporting_metrics(df: pd.DataFrame, seg_params: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Everything the notebook computes between solving optimize_row_integrated and
    generating the pivot/revenue-stream reports: toll revenue-sharing bands,
    VOT/reliability metrics (get_vot), managed-lane and general-purpose-lane PCE/
    volume/V-C, corridor totals, and the toll/revenue/transaction columns
    generate_pivot and generate_revenue_stream read.
    """
    df = df.copy()

    pm = config['pce_multipliers']
    bands = ["", "2x", "3x", "4x"]

    # --- toll revenue-sharing bands (developer vs TDOT split above MaxToll) ---
    share_cols = [
        "baseToll", "devTollShare", "tdotTollShare", "devTollShare2x", "devTollShare3x",
        "devTollShare4x", "tdotTollShare2x", "tdotTollShare3x", "tdotTollShare4x",
    ]
    df[share_cols] = df.apply(get_share, axis=1, result_type='expand')

    for band in bands:
        df[f"devTollMediumA{band}"] = df[f"devTollShare{band}"] * df["Medium A Mult Toll"]
        df[f"devTollMediumB{band}"] = df[f"devTollShare{band}"] * df["Medium B Mult Toll"]
        df[f"devTollHeavyA{band}"] = df[f"devTollShare{band}"] * df["Heavy A Mult Toll"]
        df[f"tdotTollMediumA{band}"] = df[f"tdotTollShare{band}"] * df["Medium A Mult Toll"]
        df[f"tdotTollMediumB{band}"] = df[f"tdotTollShare{band}"] * df["Medium B Mult Toll"]
        df[f"tdotTollHeavyA{band}"] = df[f"tdotTollShare{band}"] * df["Heavy A Mult Toll"]

    df["baseTollMediumA"] = df["baseToll"] * df["Medium A Mult Toll"]
    df["baseTollMediumB"] = df["baseToll"] * df["Medium B Mult Toll"]
    df["baseTollHeavyA"] = df["baseToll"] * df["Heavy A Mult Toll"]

    # --- VOT / reliability, using the same formula optimize_toll solved against ---
    vot_cols = [
        "VOT Lights", "VOT MediumA", "VOT MediumB", "VOT HeavyA", "Speed GP Real",
        "Speed ML Real", "Bonus Seg", "Time ML", "Time GP", "Time Savings", "BonusRel",
    ]
    df[vot_cols] = df.apply(lambda row: get_vot(seg_params, row, config), axis=1, result_type='expand')

    reliability_denom = df["BonusRel"] + df["Bonus Seg"] - df["Time Savings"]
    df["Reliability %"] = df["BonusRel"] / reliability_denom
    df["Bonus %"] = df["Bonus Seg"] / reliability_denom
    df["Time Savings %"] = -df["Time Savings"] / reliability_denom

    # --- managed-lane / general-purpose-lane vehicle split ---
    df["MLVeh_Lights"] = df["InScopeLights"] * df["CaptureRateLights"]
    df["GPVeh_Lights"] = df["TotalLights"] - df["MLVeh_Lights"] - df["HOV3"]

    df["MLVeh_MediumA"] = df["InScopeMediumA"] * df["CaptureRateMediumA"]
    df["GPVeh_MediumA"] = df["TotalMediumA"] - df["MLVeh_MediumA"]

    df["MLVeh_MediumB"] = df["InScopeMediumB"] * df["CaptureRateMediumB"]
    df["GPVeh_MediumB"] = df["TotalMediumB"] - df["MLVeh_MediumB"]

    df["MLVeh_HeavyA"] = df["InScopeHeavyA"] * df["CaptureRateHeavyA"]
    df["GPVeh_HeavyA"] = df["TotalHeavyA"] - df["MLVeh_HeavyA"]

    df["MLVeh"] = df["MLVeh_Lights"] + df["MLVeh_MediumA"] + df["MLVeh_MediumB"] + df["MLVeh_HeavyA"]
    df["GPVeh"] = df["GPVeh_Lights"] + df["GPVeh_MediumA"] + df["GPVeh_MediumB"] + df["GPVeh_HeavyA"] + df["TotalHeavyB"]
    df["GPVehDay"] = df["GPVeh"] * df["Hours/Day"]

    # --- PCE / volume / V-C by facility ---
    df["ML PCE"] = (
        df["MLVeh_Lights"] * pm['LV']
        + df["MLVeh_MediumA"] * pm['MVA']
        + df["MLVeh_MediumB"] * pm['MVB']
        + df["MLVeh_HeavyA"] * pm['HVA']
    )
    df["ML V/C"] = df["ML PCE"] / df["Capacity ML"]
    df["ML Volume"] = df["ML PCE"] * df["Hours/Day"]
    df["ML PCE Total"] = df["ML PCE"] * df["Hours/Day"] * df["Length"]

    df["GP PCE"] = (
        df["GPVeh_Lights"] * pm['LV']
        + df["GPVeh_MediumA"] * pm['MVA']
        + df["GPVeh_MediumB"] * pm['MVB']
        + df["GPVeh_HeavyA"] * pm['HVA']
        + df["TotalHeavyB"] * pm['HVB']
    )
    df["GP Volume"] = df["GP PCE"] * df["Hours/Day"]
    df["GP PCE Total"] = df["GP PCE"] * df["Hours/Day"] * df["Length"]

    # --- corridor totals (overwrites the pre-optimization "Highway V/C" from
    # pre_processing_vals with the post-optimization managed+GP lane total) ---
    df["Highway PCE"] = df["ML PCE"] + df["GP PCE"]
    df["Highway Volume"] = df["ML Volume"] + df["GP Volume"]
    df["Highway PCE Total"] = df["ML PCE Total"] + df["GP PCE Total"]
    df["Highway V/C"] = (df["ML PCE"] + df["GP PCE"]) / df["Capacity GP"]

    # --- per-mile tolls, blended toll, and revenue ---
    df["TollLightsPerSeg"] = df["TollLights"] * df["Length"]
    df["TollMediumAPerSeg"] = df["TollMediumA"] * df["Length"]
    df["TollMediumBPerSeg"] = df["TollMediumB"] * df["Length"]
    df["TollHeavyAPerSeg"] = df["TollHeavyA"] * df["Length"]

    df["TollBlend"] = (
        df["TollLights"] * df["MLVeh_Lights"]
        + df["TollMediumA"] * df["MLVeh_MediumA"]
        + df["TollMediumB"] * df["MLVeh_MediumB"]
        + df["TollHeavyA"] * df["MLVeh_HeavyA"]
    ) / df["MLVeh"]

    df["RevenuePerHour"] = (
        df["TollLightsPerSeg"] * df["MLVeh_Lights"]
        + df["TollMediumAPerSeg"] * df["MLVeh_MediumA"]
        + df["TollMediumBPerSeg"] * df["MLVeh_MediumB"]
        + df["TollHeavyAPerSeg"] * df["MLVeh_HeavyA"]
    )

    for band in bands:
        df[f"DevRevenuePerDay{band}"] = (
            df[f"devTollShare{band}"] * df["MLVeh_Lights"]
            + df[f"devTollMediumA{band}"] * df["MLVeh_MediumA"]
            + df[f"devTollMediumB{band}"] * df["MLVeh_MediumB"]
            + df[f"devTollHeavyA{band}"] * df["MLVeh_HeavyA"]
        ) * df["Length"] * df["Hours/Day"]

        df[f"TDOTRevenuePerDay{band}"] = (
            df[f"tdotTollShare{band}"] * df["MLVeh_Lights"]
            + df[f"tdotTollMediumA{band}"] * df["MLVeh_MediumA"]
            + df[f"tdotTollMediumB{band}"] * df["MLVeh_MediumB"]
            + df[f"tdotTollHeavyA{band}"] * df["MLVeh_HeavyA"]
        ) * df["Length"] * df["Hours/Day"]

    df["BaseRevenuePerDay"] = (
        df["baseToll"] * df["MLVeh_Lights"]
        + df["baseTollMediumA"] * df["MLVeh_MediumA"]
        + df["baseTollMediumB"] * df["MLVeh_MediumB"]
        + df["baseTollHeavyA"] * df["MLVeh_HeavyA"]
    ) * df["Length"] * df["Hours/Day"]

    df["RevenuePerHourLights"] = df["TollLightsPerSeg"] * df["MLVeh_Lights"]
    df["RevenuePerHourMediumA"] = df["TollMediumAPerSeg"] * df["MLVeh_MediumA"]
    df["RevenuePerHourMediumB"] = df["TollMediumBPerSeg"] * df["MLVeh_MediumB"]
    df["RevenuePerHourHeavyA"] = df["TollHeavyAPerSeg"] * df["MLVeh_HeavyA"]

    df["RevenuePerDay"] = df["RevenuePerHour"] * df["Hours/Day"]
    df["RevenuePerDayLights"] = df["RevenuePerHourLights"] * df["Hours/Day"]
    df["RevenuePerDayMediumA"] = df["RevenuePerHourMediumA"] * df["Hours/Day"]
    df["RevenuePerDayMediumB"] = df["RevenuePerHourMediumB"] * df["Hours/Day"]
    df["RevenuePerDayHeavyA"] = df["RevenuePerHourHeavyA"] * df["Hours/Day"]

    # --- transaction counts (managed lane) and GP-lane vehicle-hours ---
    df["TransactionsDay_Lights"] = df["Hours/Day"] * df["MLVeh_Lights"]
    df["TransactionsDay_MediumA"] = df["Hours/Day"] * df["MLVeh_MediumA"]
    df["TransactionsDay_MediumB"] = df["Hours/Day"] * df["MLVeh_MediumB"]
    df["TransactionsDay_HeavyA"] = df["Hours/Day"] * df["MLVeh_HeavyA"]
    df["TransactionsDay"] = (
        df["TransactionsDay_Lights"] + df["TransactionsDay_MediumA"]
        + df["TransactionsDay_MediumB"] + df["TransactionsDay_HeavyA"]
    )

    df["GPDay_Lights"] = df["Hours/Day"] * df["GPVeh_Lights"]
    df["GPDay_MediumA"] = df["Hours/Day"] * df["GPVeh_MediumA"]
    df["GPDay_MediumB"] = df["Hours/Day"] * df["GPVeh_MediumB"]
    df["GPDay_HeavyA"] = df["Hours/Day"] * df["GPVeh_HeavyA"]
    df["GPDay_HeavyB"] = df["Hours/Day"] * df["TotalHeavyB"]

    df["TransactionsLightsLength"] = df["TransactionsDay_Lights"] * df["Length"]
    df["TransactionsMediumALength"] = df["TransactionsDay_MediumA"] * df["Length"]
    df["TransactionsMediumBLength"] = df["TransactionsDay_MediumB"] * df["Length"]
    df["TransactionsHeavyALength"] = df["TransactionsDay_HeavyA"] * df["Length"]

    df["TotalVeh_hours"] = df["Hours/Day"] * df["TotalVeh"]

    df["GPDayLength_Lights"] = df["Length"] * df["GPDay_Lights"]
    df["GPDayLength_MediumA"] = df["Length"] * df["GPDay_MediumA"]
    df["GPDayLength_MediumB"] = df["Length"] * df["GPDay_MediumB"]
    df["GPDayLength_HeavyA"] = df["Length"] * df["GPDay_HeavyA"]
    df["GPDayLength_HeavyB"] = df["Length"] * df["GPDay_HeavyB"]

    # --- extra pivot metrics ---
    df["Difference in Travel Time"] = df["Time Savings"] / df["Time GP"]
    df["Implied Min VOT"] = 60 * df["TollLightsPerSeg"] / (df["Time GP"] - df["Time ML"] + 0.05 * df["Length"])

    # --- period ordering + GP V/C variants used by the pivot ---
    df["Period"] = pd.Categorical(df["Period"], categories=config['time_periods'], ordered=True)

    cap_gp_values = seg_params.loc[df["SegDir"].values, "Cap_GP"].values
    df["GP V/C normal"] = df["GP PCE"] / cap_gp_values
    df["GP V/C capacity factors"] = df["GP PCE"] / df["Capacity GP"]

    # NOTE: this overwrites CaptureRateLights to be a share of ALL vehicles (not just
    # in-scope ones), for reporting -- must happen last, since every MLVeh_Lights/
    # transactions/revenue calculation above needs the original, in-scope-relative
    # capture rate the optimizer actually solved.
    inscope_values = seg_params.loc[df["SegDir"].values, "Inscope"].values
    df["CaptureRateLights"] = df["CaptureRateLights"] * inscope_values

    return df

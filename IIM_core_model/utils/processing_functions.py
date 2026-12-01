"""Toll / capture-rate optimization.

How the problem is solved
-------------------------
For every (Period, SegDir, Year) row we look for the Lights toll that maximizes
managed-lane revenue, where the capture rate of each vehicle class must be
*consistent* with that toll: the share of drivers whose value of time exceeds the
toll-per-minute-saved implied by the managed-lane / GP-lane conditions those same
drivers create.

The old implementation handed all five unknowns (4 capture rates + toll) to a
general nonlinear solver (trust-constr) with equality constraints, and before that
with big-M penalties. That is slow (~8 s per row) and can stop at non-converged or
locally optimal points. This module exploits the structure of the problem instead:

1. **Equilibrium is one-dimensional.** Speeds, times, bonuses and therefore every
   class's VOT threshold depend on the capture rates only through a single number,
   the managed-lane PCE (``ml_pce``). So for a fixed toll the 4-D fixed point
   reduces to the scalar equation

       g(p) = sum_c InScope_c * PCE_c * capture_c(toll, p) - p = 0

   More ML volume -> slower ML / faster GP -> smaller time savings -> higher VOT
   threshold -> lower capture, so ``g`` is decreasing and has a single root inside
   ``[sum w_c * MinCapture, sum w_c * MaxCapture]``. It is solved by bisection,
   vectorized over many tolls at once. Capture rates are projected onto their
   bounds ``[MinCapture, max_capture]`` -- the bounded equilibrium.

2. **The toll search is one-dimensional.** With capture rates now a function of the
   toll, revenue is a function of the toll alone. It is evaluated on a dense grid
   over ``[min_toll, upper limit]`` (catches every local optimum, including the
   kinks at the MaxToll revenue-sharing bands), and the best grid point is refined
   with a bounded Brent search between its neighbours. The "ML at least as fast as
   GP" requirement is a feasibility filter on the toll, not a penalty.

No big-M constants or penalty weights are involved anywhere.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

logger = logging.getLogger("IIM_model")

# Vehicle classes the optimizer solves capture rates for, with their config keys.
_CLASSES = ("Lights", "MediumA", "MediumB", "HeavyA")
_CLASS_KEYS = ("LV", "MVA", "MVB", "HVA")
_TOLL_MULT_COLS = (None, "Medium A Mult Toll", "Medium B Mult Toll", "Heavy A Mult Toll")

# Toll search settings.
_TOLL_GRID_POINTS = 401          # grid resolution of the toll search (per row)
_TOLL_XTOL = 1e-6                # final toll precision after refinement
_BISECTION_ITERS = 60            # ml_pce bisection steps (interval shrinks by 2**-60)
_EQUILIBRIUM_WARN_TOL = 1.0      # PCE gap above which a row is reported as not in equilibrium

# Post-optimization rule: if the ML carries < _MIN_ML_PCE, step the toll down.
_MIN_ML_PCE = 1000
_TOLL_STEP = 0.02
_TOLL_FLOOR = 0.8


# ---------------------------------------------------------------------------
# Corridor physics -- the single implementation of the VOT/capture formula
# ---------------------------------------------------------------------------

def _corridor_state(ml_pce, toll_lights, row, cap_gp, config):
    """Corridor conditions for a given managed-lane PCE and Lights toll.

    ``ml_pce`` and ``toll_lights`` may be scalars or broadcastable numpy arrays, so
    the same code serves the reporting path (one value) and the optimizer (many
    tolls at once). Returns speeds, times, bonuses, VOT thresholds and the capture
    rate each class's lognormal VOT distribution implies (``calc_*``).

    This is the only implementation of the formula: the optimizer solves against
    it and get_vot reports with it, so the reported VOTs match the solved captures.
    """
    ml_pce = np.asarray(ml_pce, dtype=float)
    toll_lights = np.asarray(toll_lights, dtype=float)
    length = row["Length"]

    gp_pce = np.minimum(row["Corridor PCE"] - ml_pce, row["Max VC"] * cap_gp)

    ml_vc = (ml_pce + row["HOV3"]) / row["Capacity ML"]
    gp_vc = gp_pce / row["Capacity GP"]

    with np.errstate(divide="ignore", invalid="ignore"):
        speed_ml = row["Speed ML"] / (1 + row["Alpha ML"] * ml_vc ** row["Beta ML"])
        speed_gp = row["Speed GP"] / (1 + row["Alpha GP"] * gp_vc ** row["Beta GP"])
        time_ml = 60 * length / speed_ml
        time_gp = 60 * length / speed_gp
    time_savings = time_ml - time_gp

    bonus_rel = 0.7 * 60 * length * ((1 / speed_gp) - (1 / row["Speed GP"]))
    bonus_aux = row["BonusPeak"] if row["Period"] in ("AM-Peak", "PM-Peak") else row["BonusOffPeak"]
    bonus_per_mile = config['bonus_per_mile'].get(row["Period"], 0)
    bonus_seg = (bonus_per_mile + np.where(gp_vc > 0.3, bonus_aux, 0.0) * (gp_vc - ml_vc)) * length

    gp_faster = speed_gp > speed_ml
    bonus_seg = np.where(gp_faster, 0.0, bonus_seg)
    bonus_rel = np.where(gp_faster, 0.0, bonus_rel)

    # VOT threshold per unit of toll: $/mile toll -> $/hour of (time saved + bonuses).
    denom = time_savings - bonus_seg - bonus_rel
    with np.errstate(divide="ignore", invalid="ignore"):
        vot_per_toll = -60 * (1 - config['ETC_discount']) * length / denom

    vot_lights = vot_per_toll * toll_lights
    mu = row["B1"]
    sigma = row["B2"]
    state = {
        "speed_gp": speed_gp, "speed_ml": speed_ml,
        "time_gp": time_gp, "time_ml": time_ml, "time_savings": time_savings,
        "bonus_seg": bonus_seg, "bonus_rel": bonus_rel,
    }

    # Lognormal survival function 1 - F(v) = Phi(-(ln v - ln scale) / sigma), with
    # scale = exp(mu) * vot_multiplier. No capture at all if the ML offers no
    # advantage (non-positive Lights VOT threshold).
    has_value = vot_lights > 0
    for cls, key, mult_col in zip(_CLASSES, _CLASS_KEYS, _TOLL_MULT_COLS):
        vot = vot_lights if mult_col is None else vot_lights * row[mult_col]
        log_scale = mu + np.log(config['vot_multipliers'][key])
        with np.errstate(divide="ignore", invalid="ignore"):
            implied = ndtr(-(np.log(np.where(has_value, vot, 1.0)) - log_scale) / sigma)
        state[f"vot_{cls}"] = vot
        state[f"calc_{cls}"] = np.where(has_value, implied, 0.0)

    return state


def _class_weights(row, config):
    """PCE each class adds to the managed lane per unit of capture rate."""
    return np.array([
        row[f"InScope{cls}"] * config['pce_multipliers'][key]
        for cls, key in zip(_CLASSES, _CLASS_KEYS)
    ])


def _vot_metrics(capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, toll_lights, seg_params, row, config):
    """Corridor state for a given set of capture rates (used for reporting)."""
    captures = np.array([capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a], dtype=float)
    ml_pce = float(_class_weights(row, config) @ captures)
    s = _corridor_state(ml_pce, toll_lights, row, seg_params['Cap_GP'][row['SegDir']], config)
    return {
        "speed_gp": float(s["speed_gp"]), "speed_ml": float(s["speed_ml"]),
        "time_gp": float(s["time_gp"]), "time_ml": float(s["time_ml"]),
        "time_savings": float(s["time_savings"]),
        "bonus_seg": float(s["bonus_seg"]), "bonus_rel": float(s["bonus_rel"]),
        "vot_lights": float(s["vot_Lights"]), "vot_medium_a": float(s["vot_MediumA"]),
        "vot_medium_b": float(s["vot_MediumB"]), "vot_heavy_a": float(s["vot_HeavyA"]),
        "calc_lights": float(s["calc_Lights"]), "calc_medium_a": float(s["calc_MediumA"]),
        "calc_medium_b": float(s["calc_MediumB"]), "calc_heavy_a": float(s["calc_HeavyA"]),
    }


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


# ---------------------------------------------------------------------------
# Step 1: capture-rate equilibrium for given toll(s)
# ---------------------------------------------------------------------------

def solve_equilibrium(tolls, row, cap_gp, config, cap_lo, cap_hi):
    """Bounded capture-rate equilibrium for one or many Lights tolls.

    Finds, for each toll, the managed-lane PCE ``p`` at which the PCE generated by
    the implied capture rates (clipped to ``[cap_lo, cap_hi]``) equals ``p``. The
    gap ``g(p)`` is decreasing in ``p`` and has opposite signs at the ends of the
    feasible range, so bisection always converges.

    Returns a dict with arrays (one entry per toll): ``captures`` (4 x n),
    ``ml_pce``, ``gap`` (equilibrium residual, in PCE), ``speed_ml``, ``speed_gp``.
    """
    tolls = np.atleast_1d(np.asarray(tolls, dtype=float))
    cap_hi = max(cap_hi, cap_lo)
    w = _class_weights(row, config)[:, None]

    def supply(p):
        s = _corridor_state(p, tolls, row, cap_gp, config)
        implied = np.stack([np.broadcast_to(s[f"calc_{c}"], tolls.shape) for c in _CLASSES])
        captures = np.clip(np.nan_to_num(implied, nan=cap_lo), cap_lo, cap_hi)
        return captures, (w * captures).sum(axis=0), s

    lo = np.full(tolls.shape, w.sum() * cap_lo)
    hi = np.full(tolls.shape, w.sum() * cap_hi)
    for _ in range(_BISECTION_ITERS):
        mid = 0.5 * (lo + hi)
        _, generated, _ = supply(mid)
        too_low = generated > mid           # g(mid) > 0 -> root is above mid
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)

    # Evaluate at the upper end of the bracket. Where g is continuous this is the
    # root to ~1e-15. Where the model is discontinuous (e.g. the bonus switching
    # off as GP V/C drops below 0.3) supply can jump over the diagonal so that no
    # equilibrium exists; `hi` then always picks the conservative, low-capture side
    # of the jump, and `gap` reports the size of the jump.
    p = hi
    captures, generated, s = supply(p)
    # Report the PCE the final capture rates actually generate, so captures and
    # ml_pce are mutually consistent downstream.
    return {
        "captures": captures,
        "ml_pce": generated,
        "gap": generated - p,
        "speed_ml": np.broadcast_to(s["speed_ml"], tolls.shape),
        "speed_gp": np.broadcast_to(s["speed_gp"], tolls.shape),
    }


# ---------------------------------------------------------------------------
# Step 2: revenue-maximizing toll
# ---------------------------------------------------------------------------

def _revenue(tolls, captures, row):
    """Revenue objective (per hour, per segment) for the given tolls and captures.

    Toll up to MaxToll counts in full; above it, only the developer's share of each
    revenue band counts (50% / 25% / 10% between 1x-1.5x / 1.5x-2x / >2x MaxToll),
    except in 2025 and 2032 where the excess counts for nothing.
    """
    tolls = np.asarray(tolls, dtype=float)
    max_toll = row["MaxToll"]

    if row["Year"] not in (2025, 2032):
        share_coef = (
            0.1 * np.maximum(0, tolls - 2 * max_toll)
            + 0.25 * np.maximum(0, np.minimum(tolls - 1.5 * max_toll, 0.5 * max_toll))
            + 0.5 * np.maximum(0, np.minimum(tolls - max_toll, 0.5 * max_toll))
        )
    else:
        share_coef = 0.0

    share_lights = np.minimum(tolls, max_toll) + share_coef
    revenue = 0.0
    for i, (cls, mult_col) in enumerate(zip(_CLASSES, _TOLL_MULT_COLS)):
        mult = 1.0 if mult_col is None else row[mult_col]
        revenue = revenue + share_lights * mult * captures[i] * row["Length"] * row[f"InScope{cls}"]
    return revenue


def maximize_revenue(row, cap_gp, config, toll_lo, toll_hi, cap_lo, cap_hi):
    """Revenue-maximizing Lights toll in ``[toll_lo, toll_hi]`` subject to the
    capture-rate equilibrium and to the ML being at least as fast as the GP lanes.

    Returns ``(toll, captures, converged)``.
    """
    toll_hi = max(toll_hi, toll_lo)

    grid = np.linspace(toll_lo, toll_hi, _TOLL_GRID_POINTS) if toll_hi > toll_lo else np.array([toll_lo])
    eq = solve_equilibrium(grid, row, cap_gp, config, cap_lo, cap_hi)
    revenue = _revenue(grid, eq["captures"], row)
    feasible = (eq["speed_ml"] >= eq["speed_gp"]) & np.isfinite(revenue)

    if not feasible.any():
        # No toll keeps the ML faster than GP: take the toll closest to doing so.
        i = int(np.nanargmax(eq["speed_ml"] - eq["speed_gp"]))
        return grid[i], eq["captures"][:, i], False

    i = int(np.argmax(np.where(feasible, revenue, -np.inf)))
    best_toll, best_captures, best_rev = grid[i], eq["captures"][:, i], revenue[i]

    # Refine between the neighbouring grid points (revenue is piecewise smooth, so
    # a bounded Brent search there converges to the true optimum).
    if len(grid) > 1:
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]

        def neg_revenue(t):
            e = solve_equilibrium(t, row, cap_gp, config, cap_lo, cap_hi)
            if e["speed_ml"][0] < e["speed_gp"][0]:
                return np.inf
            return -float(_revenue(t, e["captures"], row)[0])

        res = minimize_scalar(neg_revenue, bounds=(a, b), method="bounded", options={"xatol": _TOLL_XTOL})
        if np.isfinite(res.fun) and -res.fun > best_rev:
            best_toll = float(res.x)
            best_captures = solve_equilibrium(best_toll, row, cap_gp, config, cap_lo, cap_hi)["captures"][:, 0]

    return best_toll, best_captures, True


# ---------------------------------------------------------------------------
# Business rules around the optimum
# ---------------------------------------------------------------------------

def make_constraint(row, toll, seg_params, config):
    """Upper bound for the toll search range: a relaxed cap (2x MaxToll) when the
    managed lane is already congested (speed < 55 or > 1500 PCE/lane) at the given
    toll, otherwise the configured soft cap.
    """
    cap_gp = seg_params.loc[row["SegDir"], "Cap_GP"]
    eq = solve_equilibrium(toll, row, cap_gp, config, row["MinCapture"], row["MaxCapture"])
    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = eq["captures"][:, 0]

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
        return row["MaxToll"] * 2
    return row["Soft Cap"]


def check_pce(row, toll, captures, cap_gp, config, cap_lo, cap_hi):
    """Post-optimization safety valve: if the managed lane carries less than
    _MIN_ML_PCE while the toll is above _TOLL_FLOOR, step the toll down in
    _TOLL_STEP increments (re-solving the equilibrium each time) until the lane
    fills up or the floor is reached. All candidate tolls are solved at once.
    """
    ml_pce = float(_class_weights(row, config) @ captures)
    if ml_pce >= _MIN_ML_PCE or toll <= _TOLL_FLOOR:
        return toll, captures

    n_steps = int(np.ceil((toll - _TOLL_FLOOR) / _TOLL_STEP - 1e-9))
    candidates = np.maximum(toll - _TOLL_STEP * np.arange(1, n_steps + 1), _TOLL_FLOOR)
    eq = solve_equilibrium(candidates, row, cap_gp, config, cap_lo, cap_hi)

    filled = np.nonzero(eq["ml_pce"] >= _MIN_ML_PCE)[0]
    i = int(filled[0]) if filled.size else len(candidates) - 1
    return float(candidates[i]), eq["captures"][:, i]


# ---------------------------------------------------------------------------
# Per-row driver and full-model loop
# ---------------------------------------------------------------------------

def optimize_row_integrated(row, config, seg_params, prev):
    """Solve capture rates (and, outside the Night period, the base toll) for one
    (Period, SegDir, Year) row.

    `prev` carries the previously solved row for the SAME (Period, SegDir) corridor
    at the closest earlier year (or None for that corridor's first year): its toll
    becomes this year's minimum toll, and its ML share caps this year's capture.
    """
    cap_gp = seg_params.loc[row["SegDir"], "Cap_GP"]
    cap_lo = row["MinCapture"]

    if prev is None:
        min_toll = row["MinToll"]
        max_capture = row["MaxCapture"]
        toll_limit = make_constraint(row, row["Soft Cap"], seg_params, config)
    else:
        max_capture = min(
            (1 - prev["Corridor PCE"] * (1 - prev["CaptureLights"]) / row["Corridor PCE"]) * 0.98,
            row["MaxCapture"],
        )
        min_toll = prev["TollLights"]
        toll_limit = (
            make_constraint(row, row["Soft Cap"], seg_params, config)
            if prev["TollLights"] <= row["Soft Cap"]
            else row["MaxToll"] * 2
        )

    if row["Period"] == "Night":
        toll = row["MinToll"]
        captures = solve_equilibrium(toll, row, cap_gp, config, cap_lo, max_capture)["captures"][:, 0]
    else:
        toll, captures, feasible = maximize_revenue(row, cap_gp, config, min_toll, toll_limit, cap_lo, max_capture)
        if not feasible:
            logger.warning(
                "No toll in [%.3f, %.3f] keeps the ML faster than GP for %s/%s/%s; using toll %.3f",
                min_toll, toll_limit, row["SegDir"], row["Period"], row["Year"], toll,
            )
        toll, captures = check_pce(row, toll, captures, cap_gp, config, cap_lo, max_capture)

    gap = solve_equilibrium(toll, row, cap_gp, config, cap_lo, max_capture)["gap"][0]
    if abs(gap) > _EQUILIBRIUM_WARN_TOL:
        logger.warning(
            "No capture equilibrium for %s/%s/%s at toll %.3f: capture jumps across a model "
            "discontinuity (PCE gap %.1f); using the low-capture side",
            row["SegDir"], row["Period"], row["Year"], toll, gap,
        )

    capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a = (float(c) for c in captures)
    return capture_lights, capture_medium_a, capture_medium_b, capture_heavy_a, float(toll)


def optimize_toll(df: pd.DataFrame, config: dict, seg_params: pd.DataFrame) -> pd.DataFrame:
    """Solve capture rates and tolls for every (Period, SegDir, Year) row, then layer
    on every reporting column the notebook computes downstream of that solve (revenue
    sharing, VOT/reliability, managed-lane vs. general-purpose-lane volumes, corridor
    totals, revenue and transaction counts) so the result is ready for
    generate_pivot/generate_revenue_stream.

    Rows are grouped by corridor (Period, SegDir) and walked in Year order so each
    row can reuse the previously solved year's result for the SAME corridor (see
    optimize_row_integrated).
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
            # Plain dict: scalar lookups are ~10x faster than on a pandas Series.
            row = row.to_dict()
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

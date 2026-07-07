"""
dcsfq_design_flow_v20.py

Clean steady-state DCSFQ design flow using the energy-matched formulation.

Primary design variables are now only:

    alpha, ell_s

The total JTL inductance ell_total = ell_1 + ell_2 is solved internally by
matching the static phase-critical threshold to the energy threshold:

    eta_i_c = eta_i_U,
    Delta U(eta_i_U) = 2.

The module provides:
    - single-design energy-matched solve
    - fail-fast allowed-ell_total search using forbidden fluxoid checks
    - parallel regular sweeps over (alpha, ell_s)
    - adaptive pass/fail sweeps over (alpha, ell_s)
    - switch-aware bias-margin analysis
    - masked Delaunay contour helpers for adaptive pass/fail data

All phases are raw unwrapped phases. They are never wrapped modulo 2*pi.
"""
from __future__ import annotations

import os
import math
import multiprocessing as mp
from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import root_scalar, least_squares
from scipy.spatial import Delaunay, cKDTree

try:
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
except Exception:  # pragma: no cover
    plt = None
    mtri = None

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

PI = np.pi
TWO_PI = 2.0 * np.pi

ZERO_INPUT_FORBIDDEN_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (-1, -1),
)

SWITCH_FORBIDDEN_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, -1),
    (1, 1), (-1, -1),
)

DEFAULT_ELL_TOTAL_LOWER = 1e-14
DEFAULT_ELL_TOTAL_UPPER = 2.0 * np.pi
DEFAULT_ENERGY_TARGET = 2.0


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def resolve_n_workers(n_workers: Optional[int] = None) -> int:
    if n_workers is None:
        return max(1, os.cpu_count() or 1)
    return max(1, int(n_workers))


def principal_bounds(branch_margin: float = 0.0) -> Tuple[float, float]:
    return (-0.5 * np.pi + branch_margin, 0.5 * np.pi - branch_margin)


def switch_bounds(branch_margin: float = 0.0) -> Tuple[float, float]:
    """Default branch window for switch-state continuation of J1/J3."""
    return (-0.5 * np.pi + branch_margin, 1.5 * np.pi - branch_margin)


def in_bounds(x: float, bounds: Tuple[float, float], eps: float = 1e-12) -> bool:
    lo, hi = bounds
    return (x >= lo - eps) and (x <= hi + eps)


def nearest_value(values: Sequence[float], target: float) -> float:
    arr = np.asarray(sorted(pd.unique(values)), dtype=float)
    return float(arr[np.argmin(np.abs(arr - target))])


def _safe_float(x: Any, default: float = np.nan) -> float:
    try:
        return float(x)
    except Exception:
        return default


def point_key(alpha: float, ell_s: float, ndigits: int = 14) -> Tuple[float, float]:
    return (round(float(alpha), ndigits), round(float(ell_s), ndigits))


# -----------------------------------------------------------------------------
# Zero-input synthesis for a given ell_total
# -----------------------------------------------------------------------------

def solve_phi_J2_zero_input(alpha: float, ell_s: float, phi_J1_0: float = np.pi/4) -> float:
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if ell_s <= 0:
        raise ValueError("ell_s must be positive")
    k = 1.0 / alpha
    lo, hi = principal_bounds(0.0)

    def f(q: float) -> float:
        return q + ell_s * k * np.sin(q) - phi_J1_0

    sol = root_scalar(f, bracket=(lo, hi), method="brentq", xtol=1e-14, rtol=1e-14)
    if not sol.converged:
        raise RuntimeError("zero-input phi_J2 solve failed")
    return float(sol.root)


def make_design_from_zero_input_constraints(
    alpha: float,
    ell_s: float,
    ell_total: float,
    phi_J1_0: float = np.pi/4,
    phi_J3_0: float = np.pi/4,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if alpha <= 0 or ell_s <= 0 or ell_total <= 0:
        raise ValueError("alpha, ell_s, and ell_total must be positive")

    k = 1.0 / alpha
    q0 = solve_phi_J2_zero_input(alpha, ell_s, phi_J1_0)
    p0 = phi_J1_0
    r0 = phi_J3_0

    eta_J1_0 = np.sin(p0)
    eta_J2_0 = k * np.sin(q0)
    eta_2_0 = np.sin(r0)
    eta_1_0 = eta_J1_0 + eta_J2_0
    eta_b = eta_1_0 + eta_2_0

    # General split from main-loop equation and ell_1 + ell_2 = ell_total.
    ell_1 = (ell_total * eta_2_0 + r0 - p0) / eta_b
    ell_2 = ell_total - ell_1
    if ell_1 <= 0 or ell_2 <= 0:
        raise RuntimeError(f"nonphysical inductance split: ell_1={ell_1}, ell_2={ell_2}")

    design = {
        "alpha": float(alpha),
        "ell_s": float(ell_s),
        "ell_total": float(ell_total),
        "ell_1": float(ell_1),
        "ell_2": float(ell_2),
        "eta_b": float(eta_b),
        "phi_J1_0_target": float(phi_J1_0),
        "phi_J3_0_target": float(phi_J3_0),
    }
    zero_state = reconstruct_state_from_phases(p0, q0, r0, design, operating_point="zero_input")
    zero_state["eta_i"] = 0.0
    zero_state["phi_J1_target"] = p0
    zero_state["phi_J3_target"] = r0
    zero_state["phi_J1_error"] = zero_state["phi_J1"] - p0
    zero_state["phi_J3_error"] = zero_state["phi_J3"] - r0
    return design, zero_state


# -----------------------------------------------------------------------------
# State reconstruction and analytic p-parameterized static branch
# -----------------------------------------------------------------------------

def reconstruct_state_from_phases(
    phi_J1: float,
    phi_J2: float,
    phi_J3: float,
    design: Dict[str, Any],
    eta_i: Optional[float] = None,
    n_s: int = 0,
    n_main: int = 0,
    operating_point: str = "static",
) -> Dict[str, Any]:
    alpha = float(design["alpha"])
    k = 1.0 / alpha
    ell_s = float(design["ell_s"])
    ell_1 = float(design["ell_1"])
    ell_2 = float(design["ell_2"])
    eta_b = float(design["eta_b"])

    eta_J1 = np.sin(phi_J1)
    eta_J2 = k * np.sin(phi_J2)
    eta_2 = np.sin(phi_J3)
    eta_1 = eta_J1 + eta_J2
    eta_s = (phi_J1 - phi_J2 - TWO_PI * n_s) / ell_s
    if eta_i is None:
        eta_i = eta_s - eta_J2

    current_left = eta_1 + eta_2
    current_right = eta_b
    loop_left = ell_1 * eta_1 + phi_J1
    loop_right = ell_2 * eta_2 + phi_J3 + TWO_PI * n_main

    F_current = current_left - current_right
    F_loop = loop_left - loop_right
    F_input = phi_J1 - (phi_J2 + ell_s * eta_s + TWO_PI * n_s)

    return {
        "alpha": alpha,
        "ell_s": ell_s,
        "ell_total": float(design.get("ell_total", ell_1 + ell_2)),
        "ell_1": ell_1,
        "ell_2": ell_2,
        "eta_b": eta_b,
        "eta_i": float(eta_i),
        "n_s": int(n_s),
        "n_main": int(n_main),
        "phi_J1": float(phi_J1),
        "phi_J2": float(phi_J2),
        "phi_J3": float(phi_J3),
        "eta_J1": float(eta_J1),
        "eta_J2": float(eta_J2),
        "eta_J3": float(eta_2),
        "eta_s": float(eta_s),
        "eta_1": float(eta_1),
        "eta_2": float(eta_2),
        "current_left": float(current_left),
        "current_right": float(current_right),
        "loop_left": float(loop_left),
        "loop_right": float(loop_right),
        "F_current": float(F_current),
        "F_loop": float(F_loop),
        "F_input": float(F_input),
        "residual_norm": float(np.sqrt(F_current**2 + F_loop**2 + F_input**2)),
        "operating_point": operating_point,
    }


def solve_state_for_phi_J1(
    design: Dict[str, Any],
    phi_J1: float,
    branch_margin: float = 1e-10,
) -> Optional[Dict[str, Any]]:
    """
    Solve the static branch state at a forced phi_J1=p.

    Uses the reduced scalar equation in S = eta_1:
        ell*S + p - ell_2*eta_b - asin(eta_b - S) = 0
    with principal arcsin branches for J2 and J3.
    """
    alpha = float(design["alpha"])
    k = 1.0 / alpha
    ell_1 = float(design["ell_1"])
    ell_2 = float(design["ell_2"])
    ell = ell_1 + ell_2
    eta_b = float(design["eta_b"])
    p = float(phi_J1)

    # Domain constraints:
    # sin r = eta_b - S in [-1,1]
    # sin q = (S - sin p)/k in [-1,1]
    eps = branch_margin
    S_lo = max(eta_b - 1.0 + eps, np.sin(p) - k + eps)
    S_hi = min(eta_b + 1.0 - eps, np.sin(p) + k - eps)
    if not np.isfinite(S_lo) or not np.isfinite(S_hi) or S_lo >= S_hi:
        return None

    def F(S: float) -> float:
        arg_r = eta_b - S
        if arg_r <= -1 or arg_r >= 1:
            return np.nan
        return ell * S + p - ell_2 * eta_b - np.arcsin(arg_r)

    # F is monotone increasing in S on the principal r branch, but numerical
    # endpoints can be delicate. Scan to find a sign-changing bracket.
    grid = np.linspace(S_lo, S_hi, 101)
    vals = np.array([F(s) for s in grid])
    finite = np.isfinite(vals)
    if not finite.any():
        return None

    bracket = None
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa == 0:
            bracket = (a, a)
            break
        if fa * fb <= 0:
            bracket = (a, b)
            break
    if bracket is None:
        # Try exact-ish minimum finite point only if residual is tiny.
        idx = int(np.nanargmin(np.abs(vals)))
        if abs(vals[idx]) > 1e-8:
            return None
        S = float(grid[idx])
    elif bracket[0] == bracket[1]:
        S = float(bracket[0])
    else:
        try:
            sol = root_scalar(F, bracket=bracket, method="brentq", xtol=1e-13, rtol=1e-13)
            if not sol.converged:
                return None
            S = float(sol.root)
        except Exception:
            return None

    sin_r = eta_b - S
    sin_q = (S - np.sin(p)) / k
    if sin_r < -1 - 1e-8 or sin_r > 1 + 1e-8:
        return None
    if sin_q < -1 - 1e-8 or sin_q > 1 + 1e-8:
        return None

    q = float(np.arcsin(np.clip(sin_q, -1.0, 1.0)))
    r = float(np.arcsin(np.clip(sin_r, -1.0, 1.0)))
    state = reconstruct_state_from_phases(p, q, r, design, operating_point="phi_J1_branch")
    return state


def dcsfq_system_energy_from_state(state: Dict[str, Any]) -> float:
    alpha = float(state["alpha"])
    k = 1.0 / alpha
    U = (
        0.5 * state["eta_s"]**2 * state["ell_s"]
        + 0.5 * state["eta_1"]**2 * state["ell_1"]
        + 0.5 * state["eta_2"]**2 * state["ell_2"]
        - np.cos(state["phi_J1"])
        - np.cos(state["phi_J3"])
        - k * np.cos(state["phi_J2"])
    )
    return float(U)


def static_branch_energy_curve(
    design: Dict[str, Any],
    phi_J1_min: float = np.pi/4,
    phi_J1_max: float = np.pi,
    n_points: int = 301,
    branch_margin: float = 1e-10,
) -> pd.DataFrame:
    rows = []
    for p in np.linspace(phi_J1_min, phi_J1_max, n_points):
        st = solve_state_for_phi_J1(design, p, branch_margin=branch_margin)
        if st is None:
            continue
        st = dict(st)
        st["U"] = dcsfq_system_energy_from_state(st)
        rows.append(st)
    df = pd.DataFrame(rows)
    if len(df):
        U0 = float(df.iloc[0]["U"])
        df["delta_U"] = df["U"] - U0
    return df


def compute_energy_metrics_for_design(
    design: Dict[str, Any],
    zero_state: Optional[Dict[str, Any]] = None,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    n_energy_grid: int = 301,
    branch_margin: float = 1e-10,
) -> Dict[str, Any]:
    if zero_state is None:
        zero_state = solve_state_for_phi_J1(design, np.pi/4, branch_margin=branch_margin)
    if zero_state is None:
        return {"energy_target_reached": False, "energy_fail_reason": "zero_state_missing"}

    U_zero = dcsfq_system_energy_from_state(zero_state)

    crit_state = solve_state_for_phi_J1(design, np.pi/2, branch_margin=branch_margin)
    if crit_state is None:
        return {"U_zero": U_zero, "energy_target_reached": False, "energy_fail_reason": "critical_state_missing"}
    U_crit = dcsfq_system_energy_from_state(crit_state)
    delta_U_crit = U_crit - U_zero
    eta_i_c = crit_state["eta_i"]

    # Find p_U such that U(p)-U_zero = energy_target.
    p_min = zero_state["phi_J1"]
    p_max = np.pi

    def g(p: float) -> float:
        st = solve_state_for_phi_J1(design, p, branch_margin=branch_margin)
        if st is None:
            return np.nan
        return dcsfq_system_energy_from_state(st) - U_zero - energy_target

    p_grid = np.linspace(p_min, p_max, n_energy_grid)
    vals = np.array([g(p) for p in p_grid])
    bracket = None
    for a, b, fa, fb in zip(p_grid[:-1], p_grid[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa == 0:
            bracket = (a, a)
            break
        if fa * fb <= 0:
            bracket = (a, b)
            break

    out: Dict[str, Any] = {
        "U_zero": U_zero,
        "U_crit": U_crit,
        "delta_U_crit": delta_U_crit,
        "delta_U_target": float(energy_target),
        "delta_U_crit_minus_target": delta_U_crit - energy_target,
        "eta_i_c": eta_i_c,
        "phi_J1_c": crit_state["phi_J1"],
        "phi_J2_c": crit_state["phi_J2"],
        "phi_J3_c": crit_state["phi_J3"],
    }

    if bracket is None:
        out.update({
            "energy_target_reached": False,
            "energy_fail_reason": "delta_U_target_not_reached",
            "eta_i_U": np.nan,
            "phi_J1_U": np.nan,
            "phi_J2_U": np.nan,
            "phi_J3_U": np.nan,
            "U_at_eta_i_U": np.nan,
            "delta_U_at_eta_i_U": np.nan,
            "eta_i_switch": eta_i_c,
            "switch_limiting_condition": "critical_only_energy_missing",
            "energy_eta_match_error": np.nan,
            "switch_over_critical_factor": 1.0,
        })
        return out

    try:
        if bracket[0] == bracket[1]:
            p_U = float(bracket[0])
        else:
            sol = root_scalar(g, bracket=bracket, method="brentq", xtol=1e-12, rtol=1e-12)
            if not sol.converged:
                raise RuntimeError("energy target root did not converge")
            p_U = float(sol.root)
        U_state = solve_state_for_phi_J1(design, p_U, branch_margin=branch_margin)
        if U_state is None:
            raise RuntimeError("energy target state missing")
        U_at = dcsfq_system_energy_from_state(U_state)
        eta_i_U = U_state["eta_i"]
    except Exception as e:
        out.update({
            "energy_target_reached": False,
            "energy_fail_reason": f"energy_root_failed: {type(e).__name__}: {e}",
            "eta_i_U": np.nan,
            "eta_i_switch": eta_i_c,
            "switch_limiting_condition": "critical_only_energy_failed",
            "energy_eta_match_error": np.nan,
            "switch_over_critical_factor": 1.0,
        })
        return out

    eta_i_switch = max(eta_i_c, eta_i_U)
    if eta_i_U > eta_i_c:
        limiting = "energy_matched" if abs(eta_i_U - eta_i_c) < 1e-8 else "energy_limited"
    else:
        limiting = "critical_limited" if abs(eta_i_U - eta_i_c) >= 1e-8 else "energy_matched"

    out.update({
        "energy_target_reached": True,
        "energy_fail_reason": "passed",
        "eta_i_U": eta_i_U,
        "phi_J1_U": U_state["phi_J1"],
        "phi_J2_U": U_state["phi_J2"],
        "phi_J3_U": U_state["phi_J3"],
        "U_at_eta_i_U": U_at,
        "delta_U_at_eta_i_U": U_at - U_zero,
        "eta_iU_minus_eta_ic": eta_i_U - eta_i_c,
        "energy_eta_match_error": abs(eta_i_U - eta_i_c),
        "eta_i_switch": eta_i_switch,
        "switch_limiting_condition": limiting,
        "switch_over_critical_factor": eta_i_switch / eta_i_c if eta_i_c > 0 else np.nan,
    })
    return out


# -----------------------------------------------------------------------------
# Fixed-eta_i forbidden fluxoid checks
# -----------------------------------------------------------------------------

def state_from_eta_i_offset(
    phi_J2: float,
    phi_J3: float,
    eta_i: float,
    design: Dict[str, Any],
    n_s: int = 0,
    n_main: int = 0,
) -> Dict[str, Any]:
    alpha = float(design["alpha"])
    k = 1.0 / alpha
    ell_s = float(design["ell_s"])
    eta_J2 = k * np.sin(phi_J2)
    eta_s = eta_i + eta_J2
    phi_J1 = phi_J2 + eta_s * ell_s + TWO_PI * n_s
    return reconstruct_state_from_phases(phi_J1, phi_J2, phi_J3, design, eta_i=eta_i, n_s=n_s, n_main=n_main, operating_point="forbidden_offset")


def offset_residuals_at_eta_i(x: Sequence[float], design: Dict[str, Any], eta_i: float, n_s: int, n_main: int) -> np.ndarray:
    st = state_from_eta_i_offset(float(x[0]), float(x[1]), eta_i, design, n_s=n_s, n_main=n_main)
    return np.array([st["F_current"], st["F_loop"]])


def _phase_window_check(state: Dict[str, Any], mode: str, branch_margin: float = 1e-8, phase_tol: float = 1e-8) -> bool:
    if mode == "zero":
        b1 = b2 = b3 = principal_bounds(branch_margin)
    elif mode == "switch":
        b1 = switch_bounds(branch_margin)
        b2 = principal_bounds(branch_margin)
        b3 = switch_bounds(branch_margin)
    else:
        raise ValueError("mode must be 'zero' or 'switch'")
    return (
        in_bounds(state["phi_J1"], b1, eps=phase_tol)
        and in_bounds(state["phi_J2"], b2, eps=phase_tol)
        and in_bounds(state["phi_J3"], b3, eps=phase_tol)
    )


def forbidden_state_is_physical(
    state: Dict[str, Any],
    mode: str = "zero",
    branch_margin: float = 1e-8,
    residual_tol: float = 1e-9,
    phase_tol: float = 1e-8,
) -> bool:
    if abs(state["F_current"]) > residual_tol or abs(state["F_loop"]) > residual_tol:
        return False
    if not _phase_window_check(state, mode=mode, branch_margin=branch_margin, phase_tol=phase_tol):
        return False
    return True


def find_forbidden_roots_at_eta_i(
    design: Dict[str, Any],
    eta_i: float,
    offsets: Tuple[Tuple[int, int], ...],
    mode: str = "zero",
    branch_margin: float = 1e-8,
    n_grid: int = 9,
    residual_tol: float = 1e-9,
    duplicate_tol: float = 1e-7,
) -> pd.DataFrame:
    lo2, hi2 = principal_bounds(branch_margin)
    # Initial guesses for phi2, phi3. For switch mode phi3 may lie beyond principal,
    # so use a wider guess grid for phi3.
    if mode == "switch":
        lo3, hi3 = switch_bounds(branch_margin)
    else:
        lo3, hi3 = principal_bounds(branch_margin)
    phi2_grid = np.linspace(lo2, hi2, n_grid)
    phi3_grid = np.linspace(lo3, hi3, n_grid)

    roots: List[Dict[str, Any]] = []

    for n_s, n_main in offsets:
        for q0, r0 in product(phi2_grid, phi3_grid):
            try:
                sol = least_squares(
                    lambda x: offset_residuals_at_eta_i(x, design, eta_i, n_s, n_main),
                    x0=np.array([q0, r0], dtype=float),
                    bounds=([lo2, lo3], [hi2, hi3]),
                    xtol=1e-11,
                    ftol=1e-11,
                    gtol=1e-11,
                    max_nfev=1000,
                )
            except Exception:
                continue
            st = state_from_eta_i_offset(sol.x[0], sol.x[1], eta_i, design, n_s=n_s, n_main=n_main)
            if not forbidden_state_is_physical(st, mode=mode, branch_margin=branch_margin, residual_tol=residual_tol):
                continue
            vec = np.array([st["n_s"], st["n_main"], st["phi_J1"], st["phi_J2"], st["phi_J3"]], dtype=float)
            dup = False
            for old in roots:
                old_vec = np.array([old["n_s"], old["n_main"], old["phi_J1"], old["phi_J2"], old["phi_J3"]], dtype=float)
                if np.linalg.norm(vec - old_vec) < duplicate_tol:
                    dup = True
                    break
            if not dup:
                st["solver_cost"] = float(sol.cost)
                st["solver_success"] = bool(sol.success)
                roots.append(st)
    return pd.DataFrame(roots)


def check_no_forbidden_roots_at_eta_i(
    design: Dict[str, Any],
    eta_i: float,
    offsets: Tuple[Tuple[int, int], ...],
    mode: str,
    branch_margin: float = 1e-8,
    n_grid: int = 9,
    residual_tol: float = 1e-9,
) -> Tuple[bool, pd.DataFrame]:
    df = find_forbidden_roots_at_eta_i(design, eta_i, offsets, mode=mode, branch_margin=branch_margin, n_grid=n_grid, residual_tol=residual_tol)
    return len(df) == 0, df


# -----------------------------------------------------------------------------
# Single design solve/check for a given ell_total
# -----------------------------------------------------------------------------

def solve_and_check_dcsfq_design(
    alpha: float,
    ell_s: float,
    ell_total: float,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_energy_grid: int = 301,
    run_forbidden_check: bool = True,
    n_grid_forbidden: int = 9,
    forbidden_offsets_zero: Tuple[Tuple[int, int], ...] = ZERO_INPUT_FORBIDDEN_OFFSETS,
    forbidden_offsets_switch: Tuple[Tuple[int, int], ...] = SWITCH_FORBIDDEN_OFFSETS,
    verbose: bool = False,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "alpha": alpha,
        "ell_s": ell_s,
        "ell_total": ell_total,
        "passes_filter": False,
        "fail_reason": None,
    }
    try:
        design, zero_state = make_design_from_zero_input_constraints(alpha, ell_s, ell_total)
        energy_metrics = compute_energy_metrics_for_design(design, zero_state=zero_state, energy_target=energy_target, n_energy_grid=n_energy_grid, branch_margin=branch_margin)
    except Exception as e:
        out["fail_reason"] = f"solve_failed: {type(e).__name__}: {e}"
        return {"design": None, "zero_state": None, "energy_metrics": {}, "passes_filter": False, "fail_reason": out["fail_reason"], **out}

    out.update(design)
    out.update(energy_metrics)

    passed_zero = True
    passed_switch = True
    fzero = pd.DataFrame()
    fswitch = pd.DataFrame()

    if run_forbidden_check:
        try:
            passed_zero, fzero = check_no_forbidden_roots_at_eta_i(
                design, 0.0, forbidden_offsets_zero, mode="zero", branch_margin=branch_margin, n_grid=n_grid_forbidden
            )
        except Exception as e:
            out["fail_reason"] = f"zero_forbidden_check_failed: {type(e).__name__}: {e}"
            passed_zero = False
        out["passed_nonquant_zero_input"] = bool(passed_zero)
        out["n_forbidden_roots_zero_input"] = int(len(fzero))

        if passed_zero and np.isfinite(out.get("eta_i_switch", np.nan)):
            try:
                passed_switch, fswitch = check_no_forbidden_roots_at_eta_i(
                    design, float(out["eta_i_switch"]), forbidden_offsets_switch, mode="switch", branch_margin=branch_margin, n_grid=n_grid_forbidden
                )
            except Exception as e:
                out["fail_reason"] = f"switch_forbidden_check_failed: {type(e).__name__}: {e}"
                passed_switch = False
        else:
            passed_switch = False
        out["passed_nonquant_switch"] = bool(passed_switch)
        out["n_forbidden_roots_switch"] = int(len(fswitch))
    else:
        out["passed_nonquant_zero_input"] = np.nan
        out["n_forbidden_roots_zero_input"] = np.nan
        out["passed_nonquant_switch"] = np.nan
        out["n_forbidden_roots_switch"] = np.nan

    if not energy_metrics.get("energy_target_reached", False):
        out["passes_filter"] = False
        out["fail_reason"] = energy_metrics.get("energy_fail_reason", "energy_target_not_reached")
    elif run_forbidden_check and not passed_zero:
        out["passes_filter"] = False
        out["fail_reason"] = out.get("fail_reason") or "forbidden_zero_input_fluxoid_root"
    elif run_forbidden_check and not passed_switch:
        out["passes_filter"] = False
        out["fail_reason"] = out.get("fail_reason") or "forbidden_switch_fluxoid_root"
    else:
        out["passes_filter"] = True
        out["fail_reason"] = "passed"

    return {
        "design": design,
        "zero_state": zero_state,
        "energy_metrics": energy_metrics,
        "forbidden_df_zero_input": fzero,
        "forbidden_df_switch": fswitch,
        "passes_filter": bool(out["passes_filter"]),
        "fail_reason": out["fail_reason"],
        **out,
    }


def flatten_result_for_sweep(result: Dict[str, Any], alpha: float, ell_s: float) -> Dict[str, Any]:
    keys = [
        "alpha", "ell_s", "ell_total", "ell_1", "ell_2", "eta_b",
        "eta_i_c", "eta_i_U", "eta_i_switch", "switch_limiting_condition",
        "energy_eta_match_error", "eta_iU_minus_eta_ic", "switch_over_critical_factor",
        "U_zero", "U_crit", "delta_U_crit", "delta_U_target", "delta_U_crit_minus_target",
        "phi_J1_c", "phi_J2_c", "phi_J3_c", "phi_J1_U", "phi_J2_U", "phi_J3_U",
        "passed_nonquant_zero_input", "n_forbidden_roots_zero_input",
        "passed_nonquant_switch", "n_forbidden_roots_switch",
        "passes_filter", "fail_reason",
        "ell_total_allowed_upper_bound", "ell_total_allowed_lower_bound", "ell_total_allowed_width",
        "ell_total_margin_to_allowed_upper", "ell_total_match_over_allowed_upper",
        "allowed_upper_method", "allowed_upper_fail_reason", "n_allowed_scan_points",
    ]
    row = {"alpha": alpha, "ell_s": ell_s}
    for k in keys:
        if k in result:
            row[k] = result[k]
    if "passes_filter" not in row:
        row["passes_filter"] = bool(result.get("passes_filter", False))
    if "fail_reason" not in row:
        row["fail_reason"] = result.get("fail_reason")
    return row


# -----------------------------------------------------------------------------
# Allowed ell_total search and energy-matched solve for alpha, ell_s
# -----------------------------------------------------------------------------


def _passes_forbidden_for_ell_total(
    alpha: float,
    ell_s: float,
    ell_total: float,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_grid_forbidden: int = 7,
    n_energy_grid: int = 201,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Test forbidden-state acceptability for a candidate ell_total.

    This function intentionally does NOT require the energy target to be
    reachable. That is important for fail-fast scans: very small ell_total can
    be a useful lower point even if Delta U=2 is not reachable there. The
    energy-matching root finder handles energy reachability separately.

    Logic:
        1. Build the zero-input design.
        2. Require zero-input forbidden checks to pass.
        3. If eta_i_switch can be computed, also require switch forbidden
           checks to pass.
        4. If eta_i_switch cannot be computed, treat the point as forbidden-pass
           for allowed-ell bracketing but mark the switch check as skipped.
    """
    try:
        design, zero_state = make_design_from_zero_input_constraints(alpha, ell_s, ell_total)
    except Exception as e:
        return False, {
            "alpha": alpha,
            "ell_s": ell_s,
            "ell_total": ell_total,
            "passes_filter": False,
            "fail_reason": f"design_construction_failed: {type(e).__name__}: {e}",
        }

    try:
        passed_zero, fzero = check_no_forbidden_roots_at_eta_i(
            design, 0.0, ZERO_INPUT_FORBIDDEN_OFFSETS,
            mode="zero", branch_margin=branch_margin, n_grid=n_grid_forbidden,
        )
    except Exception as e:
        return False, {
            **design,
            "passes_filter": False,
            "fail_reason": f"zero_forbidden_check_failed: {type(e).__name__}: {e}",
            "passed_nonquant_zero_input": False,
        }

    if not passed_zero:
        return False, {
            **design,
            "passes_filter": False,
            "fail_reason": "forbidden_zero_input_fluxoid_root",
            "passed_nonquant_zero_input": False,
            "n_forbidden_roots_zero_input": len(fzero),
        }

    # Try to compute switch current. If not available at this ell_total, do not
    # reject the allowed-ell interval; the energy-matching scan will skip NaNs.
    try:
        em = compute_energy_metrics_for_design(
            design, zero_state=zero_state, energy_target=energy_target,
            n_energy_grid=n_energy_grid, branch_margin=branch_margin,
        )
    except Exception as e:
        em = {"energy_target_reached": False, "energy_fail_reason": f"energy_metric_failed: {type(e).__name__}: {e}"}

    eta_switch = em.get("eta_i_switch", np.nan)
    if not np.isfinite(eta_switch):
        return True, {
            **design,
            **em,
            "passes_filter": True,
            "fail_reason": "forbidden_pass_switch_skipped_energy_missing",
            "passed_nonquant_zero_input": True,
            "n_forbidden_roots_zero_input": 0,
            "passed_nonquant_switch": np.nan,
            "n_forbidden_roots_switch": np.nan,
        }

    try:
        passed_switch, fswitch = check_no_forbidden_roots_at_eta_i(
            design, float(eta_switch), SWITCH_FORBIDDEN_OFFSETS,
            mode="switch", branch_margin=branch_margin, n_grid=n_grid_forbidden,
        )
    except Exception as e:
        return False, {
            **design,
            **em,
            "passes_filter": False,
            "fail_reason": f"switch_forbidden_check_failed: {type(e).__name__}: {e}",
            "passed_nonquant_zero_input": True,
            "passed_nonquant_switch": False,
        }

    if not passed_switch:
        return False, {
            **design,
            **em,
            "passes_filter": False,
            "fail_reason": "forbidden_switch_fluxoid_root",
            "passed_nonquant_zero_input": True,
            "n_forbidden_roots_zero_input": 0,
            "passed_nonquant_switch": False,
            "n_forbidden_roots_switch": len(fswitch),
        }

    return True, {
        **design,
        **em,
        "passes_filter": True,
        "fail_reason": "passed_forbidden_checks",
        "passed_nonquant_zero_input": True,
        "n_forbidden_roots_zero_input": 0,
        "passed_nonquant_switch": True,
        "n_forbidden_roots_switch": 0,
    }

def find_largest_allowed_ell_total(
    alpha: float,
    ell_s: float,
    ell_total_lower: float = DEFAULT_ELL_TOTAL_LOWER,
    ell_total_upper_default: float = DEFAULT_ELL_TOTAL_UPPER,
    boundary_tol: float = 1e-6,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_grid_forbidden: int = 7,
    fail_fast_forbidden_grid: int = 3,
    n_energy_grid: int = 151,
    max_bisect_iter: int = 80,
) -> Dict[str, Any]:
    """Find largest ell_total that passes forbidden checks using fail-fast bisection."""
    lower = float(ell_total_lower)
    upper = float(ell_total_upper_default)

    # 1. Coarse fail-fast at lowest ell.
    low_pass_coarse, low_res_coarse = _passes_forbidden_for_ell_total(
        alpha, ell_s, lower,
        energy_target=energy_target,
        branch_margin=branch_margin,
        n_grid_forbidden=fail_fast_forbidden_grid,
        n_energy_grid=max(51, min(n_energy_grid, 101)),
    )
    if not low_pass_coarse:
        return {
            "allowed_found": False,
            "ell_total_allowed_lower_bound": lower,
            "ell_total_allowed_upper_bound": lower,
            "ell_total_allowed_width": 0.0,
            "allowed_upper_method": "lowest_ell_failed_fast_coarse",
            "allowed_upper_fail_reason": low_res_coarse.get("fail_reason", "lowest_ell_failed"),
            "n_allowed_scan_points": 1,
        }

    # Verify lower with full grid.
    low_pass, low_res = _passes_forbidden_for_ell_total(
        alpha, ell_s, lower,
        energy_target=energy_target,
        branch_margin=branch_margin,
        n_grid_forbidden=n_grid_forbidden,
        n_energy_grid=n_energy_grid,
    )
    if not low_pass:
        return {
            "allowed_found": False,
            "ell_total_allowed_lower_bound": lower,
            "ell_total_allowed_upper_bound": lower,
            "ell_total_allowed_width": 0.0,
            "allowed_upper_method": "lowest_ell_failed_full",
            "allowed_upper_fail_reason": low_res.get("fail_reason", "lowest_ell_failed"),
            "n_allowed_scan_points": 2,
        }

    # 2. Test default upper.
    high_pass, high_res = _passes_forbidden_for_ell_total(
        alpha, ell_s, upper,
        energy_target=energy_target,
        branch_margin=branch_margin,
        n_grid_forbidden=n_grid_forbidden,
        n_energy_grid=n_energy_grid,
    )
    if high_pass:
        return {
            "allowed_found": True,
            "ell_total_allowed_lower_bound": lower,
            "ell_total_allowed_upper_bound": upper,
            "ell_total_allowed_width": upper - lower,
            "allowed_upper_method": "upper_default_passed",
            "allowed_upper_fail_reason": "passed",
            "n_allowed_scan_points": 3,
        }

    # 3. Bisect pass/fail boundary.
    lo = lower
    hi = upper
    n_eval = 3
    for _ in range(max_bisect_iter):
        if hi - lo <= boundary_tol:
            break
        mid = 0.5 * (lo + hi)
        mid_pass, _ = _passes_forbidden_for_ell_total(
            alpha, ell_s, mid,
            energy_target=energy_target,
            branch_margin=branch_margin,
            n_grid_forbidden=n_grid_forbidden,
            n_energy_grid=n_energy_grid,
        )
        n_eval += 1
        if mid_pass:
            lo = mid
        else:
            hi = mid
    return {
        "allowed_found": True,
        "ell_total_allowed_lower_bound": lower,
        "ell_total_allowed_upper_bound": lo,
        "ell_total_allowed_width": lo - lower,
        "allowed_upper_method": "bisection_boundary",
        "allowed_upper_fail_reason": high_res.get("fail_reason", "upper_default_failed"),
        "n_allowed_scan_points": n_eval,
    }


def _energy_match_function_for_ell(alpha: float, ell_s: float, ell_total: float, energy_target: float, n_energy_grid: int, branch_margin: float) -> float:
    design, zero_state = make_design_from_zero_input_constraints(alpha, ell_s, ell_total)
    em = compute_energy_metrics_for_design(design, zero_state=zero_state, energy_target=energy_target, n_energy_grid=n_energy_grid, branch_margin=branch_margin)
    if not em.get("energy_target_reached", False):
        return np.nan
    return float(em["eta_i_U"] - em["eta_i_c"])


def find_energy_match_bracket(
    alpha: float,
    ell_s: float,
    ell_lower: float,
    ell_upper: float,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    n_scan: int = 80,
    n_energy_grid: int = 201,
    branch_margin: float = 1e-8,
) -> Dict[str, Any]:
    if ell_upper <= ell_lower:
        return {"bracket_found": False, "reason": "empty_allowed_interval", "scan_df": pd.DataFrame()}
    # Mixed log/linear scan to resolve roots near low ell but still cover full range.
    log_lower = max(ell_lower, 1e-14)
    pts_log = np.geomspace(log_lower, ell_upper, max(8, n_scan // 2))
    pts_lin = np.linspace(ell_lower, ell_upper, max(8, n_scan // 2))
    pts = np.unique(np.r_[pts_log, pts_lin])
    rows = []
    for ell in pts:
        try:
            f = _energy_match_function_for_ell(alpha, ell_s, float(ell), energy_target, n_energy_grid, branch_margin)
        except Exception:
            f = np.nan
        rows.append({"ell_total": float(ell), "match_function": f})
    scan_df = pd.DataFrame(rows)
    vals = scan_df["match_function"].values
    xs = scan_df["ell_total"].values
    for a, b, fa, fb in zip(xs[:-1], xs[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa == 0:
            return {"bracket_found": True, "ell_a": a, "ell_b": a, "f_a": fa, "f_b": fa, "scan_df": scan_df}
        if fa * fb <= 0:
            return {"bracket_found": True, "ell_a": a, "ell_b": b, "f_a": fa, "f_b": fb, "scan_df": scan_df}
    return {"bracket_found": False, "reason": "no_sign_change_in_allowed_interval", "scan_df": scan_df}


def solve_and_check_energy_matched_dcsfq_design(
    alpha: float,
    ell_s: float,
    ell_total_lower: float = DEFAULT_ELL_TOTAL_LOWER,
    ell_total_upper_default: float = DEFAULT_ELL_TOTAL_UPPER,
    boundary_tol: float = 1e-6,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_grid_forbidden: int = 7,
    fail_fast_forbidden_grid: int = 3,
    n_energy_grid: int = 201,
    n_match_scan: int = 80,
    run_forbidden_check: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "alpha": float(alpha),
        "ell_s": float(ell_s),
        "passes_filter": False,
        "fail_reason": None,
    }
    allowed = find_largest_allowed_ell_total(
        alpha=alpha,
        ell_s=ell_s,
        ell_total_lower=ell_total_lower,
        ell_total_upper_default=ell_total_upper_default,
        boundary_tol=boundary_tol,
        energy_target=energy_target,
        branch_margin=branch_margin,
        n_grid_forbidden=n_grid_forbidden,
        fail_fast_forbidden_grid=fail_fast_forbidden_grid,
        n_energy_grid=n_energy_grid,
    )
    base.update(allowed)
    if not allowed.get("allowed_found", False) or allowed.get("ell_total_allowed_width", 0.0) <= 0:
        base["fail_reason"] = allowed.get("allowed_upper_fail_reason", "no_allowed_ell_total")
        return base

    ell_lo = float(allowed["ell_total_allowed_lower_bound"])
    ell_hi = float(allowed["ell_total_allowed_upper_bound"])
    bracket = find_energy_match_bracket(
        alpha=alpha,
        ell_s=ell_s,
        ell_lower=ell_lo,
        ell_upper=ell_hi,
        energy_target=energy_target,
        n_scan=n_match_scan,
        n_energy_grid=n_energy_grid,
        branch_margin=branch_margin,
    )
    scan_df = bracket.get("scan_df", pd.DataFrame())
    if not bracket.get("bracket_found", False):
        base["fail_reason"] = bracket.get("reason", "no_energy_match_bracket")
        base["ell_match_scan_df"] = scan_df
        return base

    try:
        if bracket["ell_a"] == bracket["ell_b"]:
            ell_match = float(bracket["ell_a"])
        else:
            sol = root_scalar(
                lambda ell: _energy_match_function_for_ell(alpha, ell_s, ell, energy_target, n_energy_grid, branch_margin),
                bracket=(float(bracket["ell_a"]), float(bracket["ell_b"])),
                method="brentq",
                xtol=1e-12,
                rtol=1e-12,
            )
            if not sol.converged:
                raise RuntimeError("energy-match root did not converge")
            ell_match = float(sol.root)
    except Exception as e:
        base["fail_reason"] = f"energy_match_root_failed: {type(e).__name__}: {e}"
        base["ell_match_scan_df"] = scan_df
        return base

    res = solve_and_check_dcsfq_design(
        alpha=alpha,
        ell_s=ell_s,
        ell_total=ell_match,
        energy_target=energy_target,
        branch_margin=branch_margin,
        n_energy_grid=n_energy_grid,
        run_forbidden_check=run_forbidden_check,
        n_grid_forbidden=n_grid_forbidden,
        verbose=verbose,
    )
    res.update(allowed)
    res["ell_total_margin_to_allowed_upper"] = float(ell_hi - ell_match)
    res["ell_total_match_over_allowed_upper"] = float(ell_match / ell_hi) if ell_hi > 0 else np.nan
    res["ell_match_scan_df"] = scan_df
    res["passes_filter"] = bool(res.get("passes_filter", False))
    res["fail_reason"] = res.get("fail_reason", "passed" if res["passes_filter"] else "failed_final_check")
    return res


# -----------------------------------------------------------------------------
# Parallel regular sweep over alpha, ell_s
# -----------------------------------------------------------------------------

def evaluate_one_energy_matched_design_for_sweep(
    alpha: float,
    ell_s: float,
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    try:
        res = solve_and_check_energy_matched_dcsfq_design(alpha=alpha, ell_s=ell_s, **kwargs)
        return flatten_result_for_sweep(res, alpha=alpha, ell_s=ell_s)
    except Exception as e:
        return {"alpha": alpha, "ell_s": ell_s, "passes_filter": False, "fail_reason": f"exception: {type(e).__name__}: {e}"}


def sweep_dcsfq_designs_parallel(
    alpha_values: Sequence[float],
    ell_s_values: Sequence[float],
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    show_progress: bool = True,
    return_all: bool = True,
    **solver_kwargs: Any,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Standard energy-matched sweep over (alpha, ell_s).

    ell_total is solved internally for each point. No ell_total grid is used.
    """
    points = [(float(a), float(s)) for a, s in product(alpha_values, ell_s_values)]
    rows: List[Dict[str, Any]] = []

    if n_workers is None or int(n_workers) <= 1 or parallel_backend == "serial":
        iterator = points
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(points), desc="Energy-matched sweep")
        for a, s in iterator:
            rows.append(evaluate_one_energy_matched_design_for_sweep(a, s, solver_kwargs))
    else:
        n_workers = resolve_n_workers(n_workers)
        Executor = ThreadPoolExecutor if parallel_backend == "thread" else ProcessPoolExecutor
        executor_kwargs: Dict[str, Any] = {"max_workers": n_workers}
        if parallel_backend == "process" and mp_start_method is not None:
            executor_kwargs["mp_context"] = mp.get_context(mp_start_method)
        with Executor(**executor_kwargs) as ex:
            futures = {ex.submit(evaluate_one_energy_matched_design_for_sweep, a, s, solver_kwargs): (a, s) for a, s in points}
            iterator = as_completed(futures)
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(futures), desc="Energy-matched sweep")
            for fut in iterator:
                try:
                    rows.append(fut.result())
                except Exception as e:
                    a, s = futures[fut]
                    rows.append({"alpha": a, "ell_s": s, "passes_filter": False, "fail_reason": f"executor_exception: {type(e).__name__}: {e}"})

    all_df = pd.DataFrame(rows)
    if len(all_df):
        all_df = all_df.sort_values(["alpha", "ell_s"]).reset_index(drop=True)
    pass_df = all_df[all_df.get("passes_filter", False).astype(bool)].copy() if len(all_df) else pd.DataFrame()
    if len(pass_df) and "energy_eta_match_error" in pass_df.columns:
        pass_df = pass_df.sort_values(["energy_eta_match_error", "eta_i_switch"]).reset_index(drop=True)
    if return_all:
        return pass_df, all_df
    return pass_df

# Explicit preferred alias
sweep_dcsfq_energy_matched_designs_parallel = sweep_dcsfq_designs_parallel


# -----------------------------------------------------------------------------
# Adaptive sweep over alpha, ell_s only
# -----------------------------------------------------------------------------

def _scaled_points_2d(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=float)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    spans = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (pts - mins) / spans, mins, spans


def unique_edges_from_delaunay_2d(points: np.ndarray) -> List[Tuple[int, int]]:
    if len(points) < 3:
        return []
    scaled, _, _ = _scaled_points_2d(points)
    try:
        tri = Delaunay(scaled, qhull_options="QJ")
    except Exception:
        return []
    edges = set()
    for simplex in tri.simplices:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a = int(simplex[i]); b = int(simplex[j])
            if a > b: a, b = b, a
            edges.add((a, b))
    return sorted(edges)



# Adapt-style simplex refinement utilities.
# These mirror the core idea in Adapt's refine_scalar_field: build a scaled
# Delaunay mesh, compute directional changes around each simplex, and add
# half-edge vectors from vertices along selected simplex directions.

def _adapt_cdiff(array: np.ndarray) -> np.ndarray:
    """Cyclic first difference used by Adapt: roll(-1)-current."""
    return np.roll(array, -1, axis=0) - array


def _adapt_filter_threshold(values: np.ndarray, threshold_value: float) -> np.ndarray:
    return values >= threshold_value


def _adapt_metric(
    delta_rs: np.ndarray,
    delta_fs: np.ndarray,
    criterion: str = "integral",
) -> np.ndarray:
    """Return Adapt-style edge/simplex metrics."""
    if criterion == "integral":
        return delta_fs * delta_rs
    if criterion == "integralsq":
        return delta_fs * delta_rs * delta_rs
    if criterion == "difference":
        return delta_fs
    if criterion == "slope":
        return delta_fs / np.maximum(delta_rs, 1e-300)
    if criterion == "spikes":
        integrals = delta_fs * delta_rs
        spread = np.std(integrals, axis=1)
        return np.outer(spread, np.ones(delta_rs.shape[1]))
    raise ValueError("criterion must be one of 'integral', 'integralsq', 'difference', 'slope', or 'spikes'.")


def _adapt_filter_grand(
    delta_rs: np.ndarray,
    delta_fs: np.ndarray,
    threshold: str = "one_sigma",
    criterion: str = "integral",
    resolution: float = 0.0,
    noise_level: float = 0.0,
    quantile: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adapt-style compound filter.  Returns (selected_bool, metric).

    The original Adapt package supports threshold values 'mean', 'half',
    'one_sigma', 'two_sigma', and 'non_zero'.  This implementation adds
    'quantile' so the existing DCSFQ API can keep using refine_quantile.
    """
    filter_res = _adapt_filter_threshold(delta_rs, resolution)
    filter_noise = _adapt_filter_threshold(delta_fs, noise_level)
    metric = _adapt_metric(delta_rs, delta_fs, criterion=criterion)

    if metric.size == 0:
        return np.zeros_like(metric, dtype=bool), metric

    finite_metric = metric[np.isfinite(metric)]
    if finite_metric.size == 0:
        return np.zeros_like(metric, dtype=bool), metric

    if threshold == "mean":
        cutoff = float(np.mean(finite_metric))
        filter_thres = metric >= cutoff
    elif threshold == "half":
        cutoff = 0.5 * float(np.max(finite_metric))
        filter_thres = metric >= cutoff
    elif threshold == "one_sigma":
        cutoff = float(np.mean(finite_metric) + np.std(finite_metric))
        filter_thres = metric >= cutoff
    elif threshold == "two_sigma":
        cutoff = float(np.mean(finite_metric) + 2.0 * np.std(finite_metric))
        filter_thres = metric >= cutoff
    elif threshold == "non_zero":
        filter_thres = np.abs(metric) > 1e-12
    elif threshold == "quantile":
        q = 0.75 if quantile is None else float(np.clip(quantile, 0.0, 1.0))
        cutoff = float(np.quantile(finite_metric, q))
        filter_thres = metric >= cutoff
    else:
        raise ValueError("threshold must be 'mean', 'half', 'one_sigma', 'two_sigma', 'non_zero', or 'quantile'.")

    return (filter_thres & filter_noise & filter_res), metric


def _well_scaled_delaunay_mesh_2d(points: np.ndarray) -> Tuple[Delaunay, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a Delaunay mesh in scaled coordinates and return:

        mesh, scaled_points, offsets, scales

    where scaled = (points - offsets) * scales.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")
    offsets = pts.min(axis=0)
    spans = pts.max(axis=0) - offsets
    spans = np.where(spans == 0.0, 1.0, spans)
    scales = 1.0 / spans
    scaled = (pts - offsets) * scales
    mesh = Delaunay(scaled, qhull_options="QJ")
    return mesh, scaled, offsets, scales


def _unscale_points_2d(scaled_points: np.ndarray, offsets: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return np.asarray(scaled_points, dtype=float) / scales + offsets


def _dedupe_new_points_2d(
    new_points: np.ndarray,
    existing_points: np.ndarray,
    alpha_bounds: Tuple[float, float],
    ell_s_bounds: Tuple[float, float],
    ndigits: int = 14,
    max_new_points: Optional[int] = None,
) -> List[Tuple[float, float]]:
    if new_points is None or len(new_points) == 0:
        return []
    existing = {point_key(p[0], p[1], ndigits=ndigits) for p in np.asarray(existing_points, dtype=float)}
    seen = set(existing)
    out: List[Tuple[float, float]] = []
    for p in np.asarray(new_points, dtype=float):
        a, s = float(p[0]), float(p[1])
        if not (alpha_bounds[0] <= a <= alpha_bounds[1] and ell_s_bounds[0] <= s <= ell_s_bounds[1]):
            continue
        key = point_key(a, s, ndigits=ndigits)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, s))
        if max_new_points is not None and len(out) >= int(max_new_points):
            break
    return out


def propose_simplex_scalar_refinement_points(
    points: np.ndarray,
    values: np.ndarray,
    alpha_bounds: Tuple[float, float],
    ell_s_bounds: Tuple[float, float],
    ndigits: int = 14,
    criterion: str = "integral",
    threshold: str = "quantile",
    refine_quantile: float = 0.75,
    resolution: float = 0.0,
    noise_level: float = 0.0,
    max_new_points: Optional[int] = None,
    force_edge_mask: Optional[np.ndarray] = None,
) -> List[Tuple[float, float]]:
    """
    Adapt-style scalar-field refinement in the (alpha, ell_s) plane.

    Unlike a global-edge midpoint routine, this evaluates directional changes
    around each Delaunay simplex and adds points using the local simplex vector

        p_new = p_vertex + 0.5 * (p_next - p_vertex)

    in scaled coordinates.  After the first adaptive round, the Delaunay mesh is
    no longer grid-aligned, so new points follow the gradient/geometry of the
    sampled scalar field rather than the original rectangular grid.

    Parameters
    ----------
    points:
        Array of shape (N, 2), columns [alpha, ell_s].
    values:
        Scalar values at those points.  Failed designs should usually be encoded
        as 0 so boundaries are visible to the scalar-field metric.
    force_edge_mask:
        Optional boolean matrix of shape (n_simplices, 3).  Any True directed
        edge is selected regardless of scalar threshold; useful for preserving
        pass/fail boundary refinement.
    """
    pts = np.asarray(points, dtype=float)
    vals = np.asarray(values, dtype=float).reshape(-1)
    if len(pts) < 3 or len(vals) != len(pts):
        return []

    try:
        mesh, scaled, offsets, scales = _well_scaled_delaunay_mesh_2d(pts)
    except Exception:
        return []

    n_simp = len(mesh.simplices)
    if n_simp == 0:
        return []

    delta_fs = np.zeros((n_simp, 3), dtype=float)
    delta_rs = np.zeros((n_simp, 3), dtype=float)

    for i, simplex in enumerate(mesh.simplices):
        s_points = mesh.points[simplex]
        s_values = vals[simplex]
        delta_rs[i] = np.linalg.norm(_adapt_cdiff(s_points), axis=1)
        delta_fs[i] = np.abs(_adapt_cdiff(s_values))

    selected, metric = _adapt_filter_grand(
        delta_rs,
        delta_fs,
        threshold=threshold,
        criterion=criterion,
        resolution=resolution,
        noise_level=noise_level,
        quantile=refine_quantile,
    )

    if force_edge_mask is not None:
        fem = np.asarray(force_edge_mask, dtype=bool)
        if fem.shape == selected.shape:
            selected = selected | fem

    # Keep a metric with each proposed point so max_new_points chooses the
    # strongest local gradient/boundary points first.
    records: List[Tuple[float, np.ndarray]] = []
    for i, (d, simplex) in enumerate(zip(selected, mesh.simplices)):
        half_delta_r = 0.5 * _adapt_cdiff(mesh.points[simplex])
        for edge_idx, (do_refine, vertex_index, half_vec) in enumerate(zip(d, simplex, half_delta_r)):
            if do_refine:
                score = float(metric[i, edge_idx]) if np.isfinite(metric[i, edge_idx]) else 0.0
                records.append((score, mesh.points[vertex_index] + half_vec))

    if not records:
        return []
    records.sort(key=lambda x: x[0], reverse=True)
    new_scaled = np.array([r[1] for r in records], dtype=float)
    new_orig = _unscale_points_2d(new_scaled, offsets, scales)
    return _dedupe_new_points_2d(
        new_orig,
        existing_points=pts,
        alpha_bounds=alpha_bounds,
        ell_s_bounds=ell_s_bounds,
        ndigits=ndigits,
        max_new_points=max_new_points,
    )


def propose_adaptive_refinement_points(
    all_df: pd.DataFrame,
    alpha_bounds: Tuple[float, float],
    ell_s_bounds: Tuple[float, float],
    pass_col: str = "passes_filter",
    ndigits: int = 14,
    max_new_points: Optional[int] = None,
) -> List[Tuple[float, float]]:
    """
    Adapt-style pass/fail boundary refinement.

    This uses the same simplex-direction midpoint rule as Adapt's
    refine_scalar_field, with pass/fail encoded as 0/1 and threshold='non_zero'.
    """
    if len(all_df) < 3 or pass_col not in all_df.columns:
        return []
    df = all_df.drop_duplicates(subset=["alpha", "ell_s"]).reset_index(drop=True).copy()
    pts = df[["alpha", "ell_s"]].values.astype(float)
    values = df[pass_col].astype(bool).astype(float).values
    return propose_simplex_scalar_refinement_points(
        points=pts,
        values=values,
        alpha_bounds=alpha_bounds,
        ell_s_bounds=ell_s_bounds,
        ndigits=ndigits,
        criterion="difference",
        threshold="non_zero",
        refine_quantile=0.0,
        resolution=0.0,
        noise_level=0.0,
        max_new_points=max_new_points,
    )

def sweep_dcsfq_designs_adaptive_parallel(
    alpha_values: Sequence[float],
    ell_s_values: Sequence[float],
    n_adapt_iterations: int = 4,
    max_new_points_per_iteration: Optional[int] = None,
    pass_col: str = "passes_filter",
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    show_progress: bool = True,
    return_all: bool = True,
    **solver_kwargs: Any,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    alpha_values = np.asarray(alpha_values, dtype=float)
    ell_s_values = np.asarray(ell_s_values, dtype=float)
    alpha_bounds = (float(alpha_values.min()), float(alpha_values.max()))
    ell_s_bounds = (float(ell_s_values.min()), float(ell_s_values.max()))

    pass_df, all_df = sweep_dcsfq_designs_parallel(
        alpha_values, ell_s_values,
        n_workers=n_workers,
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
        show_progress=show_progress,
        return_all=True,
        **solver_kwargs,
    )
    history = [{
        "iteration": 0,
        "stage": "initial",
        "n_total_evaluated": len(all_df),
        "n_pass": int(all_df[pass_col].astype(bool).sum()) if pass_col in all_df else 0,
        "n_fail": int((~all_df[pass_col].astype(bool)).sum()) if pass_col in all_df else len(all_df),
        "n_new_points": len(all_df),
    }]

    for it in range(1, n_adapt_iterations + 1):
        new_points = propose_adaptive_refinement_points(all_df, alpha_bounds, ell_s_bounds, pass_col=pass_col)
        if max_new_points_per_iteration is not None and len(new_points) > max_new_points_per_iteration:
            new_points = new_points[:max_new_points_per_iteration]
        if not new_points:
            history.append({
                "iteration": it, "stage": "adaptive", "n_total_evaluated": len(all_df),
                "n_pass": int(all_df[pass_col].astype(bool).sum()) if pass_col in all_df else 0,
                "n_fail": int((~all_df[pass_col].astype(bool)).sum()) if pass_col in all_df else len(all_df),
                "n_new_points": 0,
            })
            break
        new_alpha = [p[0] for p in new_points]
        new_ells = [p[1] for p in new_points]
        # Evaluate arbitrary list directly to avoid product expansion.
        rows: List[Dict[str, Any]] = []
        if n_workers is None or int(n_workers) <= 1 or parallel_backend == "serial":
            iterator = new_points
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(new_points), desc=f"Adaptive iteration {it}")
            for a, s in iterator:
                rows.append(evaluate_one_energy_matched_design_for_sweep(a, s, solver_kwargs))
        else:
            n_workers2 = resolve_n_workers(n_workers)
            Executor = ThreadPoolExecutor if parallel_backend == "thread" else ProcessPoolExecutor
            executor_kwargs: Dict[str, Any] = {"max_workers": n_workers2}
            if parallel_backend == "process" and mp_start_method is not None:
                executor_kwargs["mp_context"] = mp.get_context(mp_start_method)
            with Executor(**executor_kwargs) as ex:
                futures = {ex.submit(evaluate_one_energy_matched_design_for_sweep, a, s, solver_kwargs): (a, s) for a, s in new_points}
                iterator = as_completed(futures)
                if show_progress and tqdm is not None:
                    iterator = tqdm(iterator, total=len(futures), desc=f"Adaptive iteration {it}")
                for fut in iterator:
                    try:
                        rows.append(fut.result())
                    except Exception as e:
                        a, s = futures[fut]
                        rows.append({"alpha": a, "ell_s": s, "passes_filter": False, "fail_reason": f"executor_exception: {type(e).__name__}: {e}"})
        new_df = pd.DataFrame(rows)
        all_df = pd.concat([all_df, new_df], ignore_index=True)
        all_df = all_df.drop_duplicates(subset=["alpha", "ell_s"], keep="first").sort_values(["alpha", "ell_s"]).reset_index(drop=True)
        history.append({
            "iteration": it, "stage": "adaptive", "n_total_evaluated": len(all_df),
            "n_pass": int(all_df[pass_col].astype(bool).sum()) if pass_col in all_df else 0,
            "n_fail": int((~all_df[pass_col].astype(bool)).sum()) if pass_col in all_df else len(all_df),
            "n_new_points": len(new_df),
        })

    pass_df = all_df[all_df[pass_col].astype(bool)].copy() if pass_col in all_df else pd.DataFrame()
    if len(pass_df) and "energy_eta_match_error" in pass_df.columns:
        pass_df = pass_df.sort_values(["energy_eta_match_error", "eta_i_switch"]).reset_index(drop=True)
    history_df = pd.DataFrame(history)
    if return_all:
        return pass_df, all_df, history_df
    return pass_df

# Explicit preferred alias
sweep_dcsfq_energy_matched_designs_adaptive_parallel = sweep_dcsfq_designs_adaptive_parallel


# -----------------------------------------------------------------------------
# Bias-margin analysis using eta_i_switch = max(eta_i_c, eta_i_U)
# -----------------------------------------------------------------------------

def _solve_zero_state_for_eta_b_fixed_design(
    design_base: Dict[str, Any],
    eta_b: float,
    branch_margin: float = 1e-8,
) -> Optional[Dict[str, Any]]:
    design = dict(design_base)
    design["eta_b"] = float(eta_b)
    lo, hi = principal_bounds(branch_margin)
    guesses = np.linspace(lo, hi, 9)
    best = None
    best_norm = np.inf
    for q0, r0 in product(guesses, guesses):
        try:
            sol = least_squares(
                lambda x: offset_residuals_at_eta_i(x, design, 0.0, 0, 0),
                x0=np.array([q0, r0]),
                bounds=([lo, lo], [hi, hi]),
                xtol=1e-11, ftol=1e-11, gtol=1e-11, max_nfev=1000,
            )
            st = state_from_eta_i_offset(sol.x[0], sol.x[1], 0.0, design, 0, 0)
            norm = np.linalg.norm([st["F_current"], st["F_loop"]])
            if norm < best_norm:
                best = st; best_norm = norm
        except Exception:
            continue
    if best is None or best_norm > 1e-8:
        return None
    if not _phase_window_check(best, mode="zero", branch_margin=branch_margin):
        return None
    return best


def evaluate_bias_point_switch_aware(
    design_base: Dict[str, Any],
    eta_b: float,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_energy_grid: int = 201,
    n_grid_forbidden: int = 5,
    run_forbidden_check: bool = True,
) -> Dict[str, Any]:
    design = dict(design_base)
    design["eta_b"] = float(eta_b)
    row: Dict[str, Any] = {"eta_b": float(eta_b), "bias_valid": False, "bias_fail_reason": None}
    zero = _solve_zero_state_for_eta_b_fixed_design(design, eta_b, branch_margin=branch_margin)
    if zero is None:
        row["bias_fail_reason"] = "zero_state_missing"
        return row
    em = compute_energy_metrics_for_design(design, zero_state=zero, energy_target=energy_target, n_energy_grid=n_energy_grid, branch_margin=branch_margin)
    row.update(em)
    if not em.get("energy_target_reached", False):
        row["bias_fail_reason"] = em.get("energy_fail_reason", "energy_missing")
        return row
    if run_forbidden_check:
        p0, _ = check_no_forbidden_roots_at_eta_i(design, 0.0, ZERO_INPUT_FORBIDDEN_OFFSETS, mode="zero", branch_margin=branch_margin, n_grid=n_grid_forbidden)
        ps, _ = check_no_forbidden_roots_at_eta_i(design, em["eta_i_switch"], SWITCH_FORBIDDEN_OFFSETS, mode="switch", branch_margin=branch_margin, n_grid=n_grid_forbidden)
        if not p0:
            row["bias_fail_reason"] = "forbidden_zero"
            return row
        if not ps:
            row["bias_fail_reason"] = "forbidden_switch"
            return row
    row["bias_valid"] = True
    row["bias_fail_reason"] = "passed"
    return row


def estimate_switch_aware_bias_margin_for_design(
    design: Dict[str, Any],
    eta_b_nominal: Optional[float] = None,
    eta_b_min: Optional[float] = None,
    eta_b_max: Optional[float] = None,
    n_bias: int = 101,
    energy_target: float = DEFAULT_ENERGY_TARGET,
    branch_margin: float = 1e-8,
    n_energy_grid: int = 151,
    n_grid_forbidden: int = 5,
    run_forbidden_check: bool = True,
) -> Dict[str, Any]:
    if eta_b_nominal is None:
        eta_b_nominal = float(design["eta_b"])
    if eta_b_min is None:
        eta_b_min = max(1e-6, 0.2 * eta_b_nominal)
    if eta_b_max is None:
        eta_b_max = 1.6 * eta_b_nominal
    vals = np.linspace(float(eta_b_min), float(eta_b_max), int(n_bias))
    rows = [evaluate_bias_point_switch_aware(design, b, energy_target=energy_target, branch_margin=branch_margin, n_energy_grid=n_energy_grid, n_grid_forbidden=n_grid_forbidden, run_forbidden_check=run_forbidden_check) for b in vals]
    df = pd.DataFrame(rows)
    valid = df["bias_valid"].astype(bool).values if len(df) else np.array([], dtype=bool)
    if not valid.any():
        return {
            "margin_found": False,
            "eta_b_min": np.nan, "eta_b_max": np.nan, "eta_b_width": np.nan, "eta_b_center": np.nan,
            "eta_b_nominal": eta_b_nominal,
            "eta_b_over_eta_b_center": np.nan,
            "eta_b_margin_lower": np.nan, "eta_b_margin_upper": np.nan, "eta_b_margin_min_to_edge": np.nan,
            "bias_margin_df": df,
        }
    # Choose contiguous valid segment containing nominal if possible, else widest.
    intervals = []
    start = None
    for i, v in enumerate(valid):
        if v and start is None:
            start = i
        if start is not None and ((not v) or i == len(valid)-1):
            end = i if v and i == len(valid)-1 else i-1
            intervals.append((start, end))
            start = None
    chosen = None
    for a, b in intervals:
        if vals[a] <= eta_b_nominal <= vals[b]:
            chosen = (a, b); break
    if chosen is None:
        chosen = max(intervals, key=lambda ab: vals[ab[1]] - vals[ab[0]])
    a, b = chosen
    bmin = float(vals[a]); bmax = float(vals[b]); center = 0.5 * (bmin + bmax); width = bmax - bmin
    lower = eta_b_nominal - bmin
    upper = bmax - eta_b_nominal
    return {
        "margin_found": True,
        "eta_b_min": bmin,
        "eta_b_max": bmax,
        "eta_b_width": width,
        "eta_b_center": center,
        "eta_b_nominal": eta_b_nominal,
        "eta_b_over_eta_b_center": eta_b_nominal / center if center != 0 else np.nan,
        "eta_b_margin_lower": lower,
        "eta_b_margin_upper": upper,
        "eta_b_margin_min_to_edge": min(lower, upper),
        "bias_margin_df": df,
    }


def compute_bias_margin_for_sweep_row(row: pd.Series, **kwargs: Any) -> Dict[str, Any]:
    design = {
        "alpha": float(row["alpha"]),
        "ell_s": float(row["ell_s"]),
        "ell_total": float(row["ell_total"]),
        "ell_1": float(row["ell_1"]),
        "ell_2": float(row["ell_2"]),
        "eta_b": float(row["eta_b"]),
    }
    try:
        margin = estimate_switch_aware_bias_margin_for_design(design, eta_b_nominal=float(row["eta_b"]), **kwargs)
    except Exception as e:
        margin = {"margin_found": False, "margin_error": f"{type(e).__name__}: {e}"}
    # Do not place nested DataFrame into margin_df.
    margin.pop("bias_margin_df", None)
    return margin


def _result_to_scalar_row(result: Union[pd.Series, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Convert a single design result or DataFrame row into a flat scalar row.

    solve_and_check_energy_matched_dcsfq_design(...) returns a dictionary that
    includes nested objects such as DataFrames.  Those are useful for diagnostic
    plots but should not be carried into a sweep-style results table.
    """
    if isinstance(result, pd.Series):
        result = result.to_dict()
    elif not isinstance(result, dict):
        raise TypeError("result must be a pandas Series or a result dictionary")

    scalar_types = (str, bool, int, float, np.integer, np.floating, type(None))
    out: Dict[str, Any] = {}
    for key, value in result.items():
        if isinstance(value, scalar_types):
            out[key] = value
    return out


def add_bias_margin_to_design_result(
    result: Union[pd.Series, Dict[str, Any]],
    **margin_kwargs: Any,
) -> Dict[str, Any]:
    """
    Add switch-aware bias-margin metrics to one design result dictionary.

    This is the single-design counterpart of add_bias_margins_to_sweep_df(...).
    It is intended for the output of solve_and_check_energy_matched_dcsfq_design(...).

    Returns a flat dictionary containing the original scalar result fields plus
    the bias-margin fields.  The nested bias_margin_df is intentionally removed
    from the returned dictionary; call estimate_switch_aware_bias_margin_for_design
    directly if you want the full sampled margin curve.
    """
    row = _result_to_scalar_row(result)
    margin = compute_bias_margin_for_sweep_row(pd.Series(row), **margin_kwargs)
    out = dict(row)
    out.update(margin)
    return out


def add_bias_margins_to_sweep_df(
    sweep_df: Union[pd.DataFrame, pd.Series, Dict[str, Any], Sequence[Dict[str, Any]]],
    n_workers: Optional[int] = None,
    parallel_backend: str = "thread",
    show_progress: bool = True,
    **margin_kwargs: Any,
) -> pd.DataFrame:
    """
    Add switch-aware bias-margin metrics to one or more design results.

    Accepted inputs:
        - a sweep DataFrame, as returned by sweep_dcsfq_designs_parallel(...);
        - one result dictionary from solve_and_check_energy_matched_dcsfq_design(...);
        - a pandas Series row;
        - a sequence of result dictionaries.

    Returns a DataFrame containing the original scalar columns plus margin columns.
    """
    input_was_single = isinstance(sweep_df, (dict, pd.Series))

    if isinstance(sweep_df, pd.DataFrame):
        df_in = sweep_df.copy()
    elif isinstance(sweep_df, pd.Series):
        df_in = pd.DataFrame([_result_to_scalar_row(sweep_df)])
    elif isinstance(sweep_df, dict):
        df_in = pd.DataFrame([_result_to_scalar_row(sweep_df)])
    else:
        # Treat as a sequence of result dictionaries / rows.
        df_in = pd.DataFrame([_result_to_scalar_row(row) for row in sweep_df])

    # Backward-compatible alias: older examples used n_theta for sampled curves.
    # The switch-aware margin code samples bias directly, so n_bias is the
    # corresponding argument name.
    if "n_theta" in margin_kwargs and "n_bias" not in margin_kwargs:
        margin_kwargs["n_bias"] = margin_kwargs.pop("n_theta")

    rows = []
    indices = list(range(len(df_in)))

    if len(df_in) == 0:
        return df_in.copy()

    if n_workers is None or int(n_workers) <= 1 or parallel_backend == "serial":
        iterator = indices
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(indices), desc="Bias margins")
        for i in iterator:
            rows.append(compute_bias_margin_for_sweep_row(df_in.iloc[i], **margin_kwargs))
    else:
        Executor = ThreadPoolExecutor if parallel_backend == "thread" else ProcessPoolExecutor
        with Executor(max_workers=resolve_n_workers(n_workers)) as ex:
            futures = {ex.submit(compute_bias_margin_for_sweep_row, df_in.iloc[i], **margin_kwargs): i for i in indices}
            iterator = as_completed(futures)
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(futures), desc="Bias margins")
            result_by_idx = {}
            for fut in iterator:
                result_by_idx[futures[fut]] = fut.result()
            rows = [result_by_idx[i] for i in indices]

    margin_df = pd.concat([df_in.reset_index(drop=True), pd.DataFrame(rows).reset_index(drop=True)], axis=1)
    if "margin_found" in margin_df.columns:
        margin_df["margin_found_float"] = margin_df["margin_found"].astype(float)
    return margin_df


# -----------------------------------------------------------------------------
# Plotting helpers. These work directly in (alpha, ell_s), no ell_total slicing.
# -----------------------------------------------------------------------------

def contour_metric(
    df: pd.DataFrame,
    z_col: str,
    x_col: str = "alpha",
    y_col: str = "ell_s",
    require_pass: bool = True,
    pass_col: str = "passes_filter",
    levels: int = 25,
    show_points: bool = True,
    title: Optional[str] = None,
):
    if plt is None or mtri is None:
        raise RuntimeError("matplotlib is required for plotting")
    plot_df = df.copy()
    if require_pass and pass_col in plot_df.columns:
        plot_df = plot_df[plot_df[pass_col].astype(bool)].copy()
    plot_df = plot_df[np.isfinite(plot_df[z_col])].drop_duplicates(subset=[x_col, y_col])
    if len(plot_df) < 3:
        raise ValueError(f"not enough points to contour {z_col}")
    x = plot_df[x_col].values; y = plot_df[y_col].values; z = plot_df[z_col].values
    tri = mtri.Triangulation(x, y)
    fig, ax = plt.subplots(figsize=(7, 5))
    cf = ax.tricontourf(tri, z, levels=levels)
    fig.colorbar(cf, ax=ax, label=z_col)
    try:
        cs = ax.tricontour(tri, z, levels=max(5, levels//2), linewidths=0.6)
        ax.clabel(cs, inline=True, fontsize=8)
    except Exception:
        pass
    if show_points:
        ax.scatter(x, y, s=10)
    ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(title or z_col)
    fig.tight_layout()
    return fig, ax, plot_df


def _prepare_masked_triangulation(
    value_df: pd.DataFrame,
    all_sweep_df: Optional[pd.DataFrame],
    z_col: str,
    x_col: str = "alpha",
    y_col: str = "ell_s",
    pass_col: str = "passes_filter",
    triangle_valid_rule: str = "majority",
    z_fill_method: str = "nearest",
    mask_long_edges: bool = False,
    max_edge_length_quantile: float = 0.95,
) -> Tuple[pd.DataFrame, Any, np.ndarray]:
    if mtri is None:
        raise RuntimeError("matplotlib is required")
    mesh_df = all_sweep_df.copy() if all_sweep_df is not None else value_df.copy()
    mesh_df = mesh_df.drop_duplicates(subset=[x_col, y_col]).reset_index(drop=True)
    vals = value_df.drop_duplicates(subset=[x_col, y_col])[[x_col, y_col, z_col]].copy()
    mesh_df = mesh_df.merge(vals, on=[x_col, y_col], how="left", suffixes=("", "_value"))
    if pass_col not in mesh_df.columns:
        mesh_df[pass_col] = np.isfinite(mesh_df[z_col])
    valid_vertex = mesh_df[pass_col].astype(bool).values & np.isfinite(mesh_df[z_col].values)
    z = mesh_df[z_col].values.astype(float)
    if np.any(~np.isfinite(z)):
        finite = np.isfinite(z)
        if finite.any() and z_fill_method == "nearest":
            pts = mesh_df[[x_col, y_col]].values.astype(float)
            tree = cKDTree(pts[finite])
            _, idx = tree.query(pts[~finite])
            z[~finite] = z[finite][idx]
        else:
            z[~np.isfinite(z)] = 0.0
    x = mesh_df[x_col].values.astype(float); y = mesh_df[y_col].values.astype(float)
    tri = mtri.Triangulation(x, y)
    triangles = tri.triangles
    counts = np.sum(valid_vertex[triangles], axis=1)
    if triangle_valid_rule == "all":
        mask = counts < 3
    elif triangle_valid_rule == "any":
        mask = counts < 1
    elif triangle_valid_rule == "majority":
        mask = counts < 2
    else:
        raise ValueError("triangle_valid_rule must be 'all', 'majority', or 'any'")
    if mask_long_edges and len(triangles):
        pts = np.c_[x, y]
        edge_lengths = []
        for t in triangles:
            d01 = np.linalg.norm(pts[t[0]] - pts[t[1]])
            d12 = np.linalg.norm(pts[t[1]] - pts[t[2]])
            d20 = np.linalg.norm(pts[t[2]] - pts[t[0]])
            edge_lengths.append(max(d01, d12, d20))
        edge_lengths = np.asarray(edge_lengths)
        cutoff = np.quantile(edge_lengths, max_edge_length_quantile)
        mask = mask | (edge_lengths > cutoff)
    tri.set_mask(mask)
    return mesh_df, tri, z


def contour_masked_by_pass_fail(
    value_df: pd.DataFrame,
    all_sweep_df: Optional[pd.DataFrame] = None,
    z_col: str = "eta_i_switch",
    x_col: str = "alpha",
    y_col: str = "ell_s",
    pass_col: str = "passes_filter",
    triangle_valid_rule: str = "majority",
    z_fill_method: str = "nearest",
    levels: int = 25,
    show_points: bool = True,
    show_failed_points: bool = True,
    title: Optional[str] = None,
    mask_long_edges: bool = False,
    max_edge_length_quantile: float = 0.95,
    return_mesh_df: bool = False,
):
    if plt is None:
        raise RuntimeError("matplotlib is required")
    mesh_df, tri, z = _prepare_masked_triangulation(
        value_df=value_df, all_sweep_df=all_sweep_df, z_col=z_col,
        x_col=x_col, y_col=y_col, pass_col=pass_col,
        triangle_valid_rule=triangle_valid_rule, z_fill_method=z_fill_method,
        mask_long_edges=mask_long_edges, max_edge_length_quantile=max_edge_length_quantile,
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    cf = ax.tricontourf(tri, z, levels=levels)
    fig.colorbar(cf, ax=ax, label=z_col)
    try:
        cs = ax.tricontour(tri, z, levels=max(5, levels//2), linewidths=0.6)
        ax.clabel(cs, inline=True, fontsize=8)
    except Exception:
        pass
    if show_points:
        passed = mesh_df[mesh_df[pass_col].astype(bool)]
        ax.scatter(passed[x_col], passed[y_col], s=12, label="pass")
    if show_failed_points:
        failed = mesh_df[~mesh_df[pass_col].astype(bool)]
        if len(failed):
            ax.scatter(failed[x_col], failed[y_col], s=14, marker="x", label="fail")
    ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(title or z_col)
    if show_points or show_failed_points:
        ax.legend(loc="best")
    fig.tight_layout()
    if return_mesh_df:
        return fig, ax, mesh_df, tri
    return fig, ax, tri

# Backward-compatible alias, but no ell_total slicing is performed.
contour_unfixed_masked_by_pass_fail = contour_masked_by_pass_fail


def plot_adaptive_pass_fail(all_sweep_df: pd.DataFrame, x_col: str = "alpha", y_col: str = "ell_s", pass_col: str = "passes_filter", title: Optional[str] = None):
    if plt is None:
        raise RuntimeError("matplotlib is required")
    fig, ax = plt.subplots(figsize=(7, 5))
    passed = all_sweep_df[all_sweep_df[pass_col].astype(bool)]
    failed = all_sweep_df[~all_sweep_df[pass_col].astype(bool)]
    if len(failed):
        ax.scatter(failed[x_col], failed[y_col], marker="x", label="fail")
    if len(passed):
        ax.scatter(passed[x_col], passed[y_col], marker="o", label="pass")
    ax.set_xlabel(x_col); ax.set_ylabel(y_col); ax.set_title(title or "Adaptive pass/fail map")
    ax.legend(); fig.tight_layout()
    return fig, ax


# -----------------------------------------------------------------------------
# Convenience plotting for ell-matching scan
# -----------------------------------------------------------------------------

def plot_ell_matching_scan(result: Dict[str, Any]):
    if plt is None:
        raise RuntimeError("matplotlib is required")
    scan_df = result.get("ell_match_scan_df")
    if scan_df is None or len(scan_df) == 0:
        raise ValueError("result does not contain a non-empty ell_match_scan_df")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(scan_df["ell_total"], scan_df["match_function"], marker="o", linestyle="-")
    ax.axhline(0, linewidth=0.8)
    if np.isfinite(result.get("ell_total", np.nan)):
        ax.axvline(result["ell_total"], linestyle="--", label=r"energy-matched $\ell$")
        ax.legend()
    ax.set_xlabel(r"$\ell_{total}$")
    ax.set_ylabel(r"$\eta_{i,U}-\eta_{i,c}$")
    ax.set_title("Energy-matching scan")
    fig.tight_layout()
    return fig, ax

# -----------------------------------------------------------------------------
# Figure-of-merit sweep and adaptive refinement
# -----------------------------------------------------------------------------

def compute_design_figure_of_merit(
    eta_b_width: float,
    eta_b: float,
    eta_i_switch: float,
) -> float:
    """
    Compute the DCSFQ static design figure of merit:

        F = eta_b_width**2 / (eta_b * eta_i_switch)

    Designs with missing/nonphysical inputs receive F = 0.
    """
    eta_b_width = _safe_float(eta_b_width)
    eta_b = _safe_float(eta_b)
    eta_i_switch = _safe_float(eta_i_switch)
    if not (np.isfinite(eta_b_width) and np.isfinite(eta_b) and np.isfinite(eta_i_switch)):
        return 0.0
    if eta_b_width <= 0 or eta_b <= 0 or eta_i_switch <= 0:
        return 0.0
    return float((eta_b_width ** 2) / (eta_b * eta_i_switch))


def add_figure_of_merit_columns(
    df: pd.DataFrame,
    f_col: str = "F_merit",
) -> pd.DataFrame:
    """
    Add figure-of-merit columns to a DataFrame that already contains
    eta_b_width, eta_b, and eta_i_switch.

    Failing designs, designs without valid bias margins, and designs with
    nonfinite values are assigned F = 0.  A backward-friendly alias Fmerit is
    also added.
    """
    out = df.copy()
    if len(out) == 0:
        out[f_col] = []
        out["Fmerit"] = []
        return out

    values = []
    for row in out.itertuples(index=False):
        rowd = row._asdict()
        passes = bool(rowd.get("passes_filter", False))
        margin_found = bool(rowd.get("margin_found", False)) if "margin_found" in rowd else True
        if not passes or not margin_found:
            values.append(0.0)
            continue
        values.append(
            compute_design_figure_of_merit(
                rowd.get("eta_b_width", np.nan),
                rowd.get("eta_b", np.nan),
                rowd.get("eta_i_switch", np.nan),
            )
        )
    out[f_col] = np.asarray(values, dtype=float)
    out["Fmerit"] = out[f_col]
    out["F_merit_is_positive"] = out[f_col] > 0
    return out


def add_bias_margins_and_figure_of_merit(
    all_df: pd.DataFrame,
    f_col: str = "F_merit",
    pass_col: str = "passes_filter",
    n_workers: Optional[int] = None,
    parallel_backend: str = "thread",
    show_progress: bool = True,
    **margin_kwargs: Any,
) -> pd.DataFrame:
    """
    Add switch-aware bias margins and the scalar figure of merit to an
    evaluated design DataFrame.

    The input may contain both passing and failing designs.  Bias margins are
    calculated only for rows whose pass_col is True.  Failing rows are retained
    and assigned F = 0.

    Required design columns for passing rows:
        alpha, ell_s, ell_total, ell_1, ell_2, eta_b, eta_i_switch

    Figure of merit:
        F = eta_b_width**2 / (eta_b * eta_i_switch)
    """
    if len(all_df) == 0:
        out = all_df.copy()
        out[f_col] = []
        out["Fmerit"] = []
        return out

    out = all_df.copy().reset_index(drop=True)
    if pass_col not in out.columns:
        out[pass_col] = False

    # Pre-create margin fields so failing rows are explicit and easy to plot.
    margin_defaults = {
        "margin_found": False,
        "eta_b_min": np.nan,
        "eta_b_max": np.nan,
        "eta_b_width": np.nan,
        "eta_b_center": np.nan,
        "eta_b_nominal": np.nan,
        "eta_b_over_eta_b_center": np.nan,
        "eta_b_margin_lower": np.nan,
        "eta_b_margin_upper": np.nan,
        "eta_b_margin_min_to_edge": np.nan,
    }
    for k, v in margin_defaults.items():
        if k not in out.columns:
            out[k] = v

    passing_idx = out.index[out[pass_col].astype(bool)].tolist()
    if passing_idx:
        # Pass only the physical design columns into add_bias_margins_to_sweep_df.
        # Otherwise pre-created margin columns in `out` would be concatenated with
        # newly computed margin columns and produce duplicate column names.
        required_cols = [
            "alpha", "ell_s", "ell_total", "ell_1", "ell_2", "eta_b",
            "eta_i_switch", "passes_filter", "fail_reason",
        ]
        available_cols = [c for c in required_cols if c in out.columns]
        passing_rows = out.loc[passing_idx, available_cols].copy()
        margin_df = add_bias_margins_to_sweep_df(
            passing_rows,
            n_workers=n_workers,
            parallel_backend=parallel_backend,
            show_progress=show_progress,
            **margin_kwargs,
        )
        # Copy only margin columns back, avoiding duplicate design columns.
        margin_cols = [
            "margin_found", "margin_error", "eta_b_min", "eta_b_max", "eta_b_width",
            "eta_b_center", "eta_b_nominal", "eta_b_over_eta_b_center",
            "eta_b_margin_lower", "eta_b_margin_upper", "eta_b_margin_min_to_edge",
            "margin_found_float",
        ]
        for c in margin_cols:
            if c in margin_df.columns:
                out.loc[passing_idx, c] = margin_df[c].values

    out = add_figure_of_merit_columns(out, f_col=f_col)
    return out


def refine_figure_of_merit_margins(
    df: pd.DataFrame,
    f_col: str = "F_merit",
    pass_col: str = "passes_filter",
    top_n: Optional[int] = None,
    margin_kwargs: Optional[Dict[str, Any]] = None,
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Recompute switch-aware bias margins and F for a selected subset of rows.

    This is intended for the expensive final pass after an adaptive FOM sweep.
    During adaptive refinement, use coarse margin settings such as small n_bias
    and n_energy_grid.  Then call this function on the final DataFrame with
    more accurate margin settings, optionally only for the top-N designs by F.

    Parameters
    ----------
    df:
        DataFrame containing solved designs and preliminary F values.
    top_n:
        If None, recompute all passing rows.  If an integer, recompute only the
        top-N passing rows ranked by the current f_col.  Non-selected rows are
        retained unchanged.
    margin_kwargs:
        Passed through to add_bias_margins_to_sweep_df / estimate_switch_aware_bias_margin_for_design.
    """
    if len(df) == 0:
        return df.copy()

    out = df.copy().reset_index(drop=True)
    margin_kwargs = dict(margin_kwargs or {})
    if pass_col not in out.columns:
        out[pass_col] = False

    candidates = out.index[out[pass_col].astype(bool)].tolist()
    if not candidates:
        return add_figure_of_merit_columns(out, f_col=f_col)

    if top_n is not None:
        if f_col in out.columns:
            ranked = out.loc[candidates].copy()
            ranked["__rank_f__"] = pd.to_numeric(ranked[f_col], errors="coerce").fillna(0.0)
            candidates = ranked.sort_values("__rank_f__", ascending=False).head(int(top_n)).index.tolist()
        else:
            candidates = candidates[:int(top_n)]

    required_cols = [
        "alpha", "ell_s", "ell_total", "ell_1", "ell_2", "eta_b",
        "eta_i_switch", "passes_filter", "fail_reason",
    ]
    available_cols = [c for c in required_cols if c in out.columns]
    selected_rows = out.loc[candidates, available_cols].copy()

    margin_df = add_bias_margins_to_sweep_df(
        selected_rows,
        n_workers=n_workers,
        parallel_backend=parallel_backend,
        show_progress=show_progress,
        **margin_kwargs,
    )

    margin_cols = [
        "margin_found", "margin_error", "eta_b_min", "eta_b_max", "eta_b_width",
        "eta_b_center", "eta_b_nominal", "eta_b_over_eta_b_center",
        "eta_b_margin_lower", "eta_b_margin_upper", "eta_b_margin_min_to_edge",
        "margin_found_float",
    ]
    for c in margin_cols:
        if c in margin_df.columns:
            out.loc[candidates, c] = margin_df[c].values

    out = add_figure_of_merit_columns(out, f_col=f_col)
    return out


def _evaluate_arbitrary_energy_matched_points_parallel(
    points: Sequence[Tuple[float, float]],
    solver_kwargs: Optional[Dict[str, Any]] = None,
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    show_progress: bool = True,
    progress_desc: str = "Energy-matched points",
) -> pd.DataFrame:
    """Evaluate an arbitrary list of (alpha, ell_s) points."""
    solver_kwargs = dict(solver_kwargs or {})
    points = [(float(a), float(s)) for a, s in points]
    rows: List[Dict[str, Any]] = []
    if len(points) == 0:
        return pd.DataFrame()

    if n_workers is None or int(n_workers) <= 1 or parallel_backend == "serial":
        iterator = points
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(points), desc=progress_desc)
        for a, s in iterator:
            rows.append(evaluate_one_energy_matched_design_for_sweep(a, s, solver_kwargs))
    else:
        n_workers2 = resolve_n_workers(n_workers)
        Executor = ThreadPoolExecutor if parallel_backend == "thread" else ProcessPoolExecutor
        executor_kwargs: Dict[str, Any] = {"max_workers": n_workers2}
        if parallel_backend == "process" and mp_start_method is not None:
            executor_kwargs["mp_context"] = mp.get_context(mp_start_method)
        with Executor(**executor_kwargs) as ex:
            futures = {ex.submit(evaluate_one_energy_matched_design_for_sweep, a, s, solver_kwargs): (a, s) for a, s in points}
            iterator = as_completed(futures)
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(futures), desc=progress_desc)
            for fut in iterator:
                a, s = futures[fut]
                try:
                    rows.append(fut.result())
                except Exception as e:
                    rows.append({"alpha": a, "ell_s": s, "passes_filter": False, "fail_reason": f"executor_exception: {type(e).__name__}: {e}"})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["alpha", "ell_s"]).reset_index(drop=True)
    return df


def sweep_dcsfq_designs_fom_parallel(
    alpha_values: Sequence[float],
    ell_s_values: Sequence[float],
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    margin_n_workers: Optional[int] = None,
    margin_parallel_backend: str = "process",
    show_progress: bool = True,
    return_all: bool = True,
    f_col: str = "F_merit",
    solver_kwargs: Optional[Dict[str, Any]] = None,
    margin_kwargs: Optional[Dict[str, Any]] = None,
    **legacy_solver_kwargs: Any,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Regular two-parameter sweep over (alpha, ell_s) with figure-of-merit
    calculation.

    Steps:
        1. Solve the energy-matched design for each (alpha, ell_s).
        2. Failing designs are retained and assigned F = 0.
        3. Bias margins are calculated for passing designs.
        4. F = eta_b_width**2 / (eta_b * eta_i_switch) is added.

    solver_kwargs are passed to solve_and_check_energy_matched_dcsfq_design.
    margin_kwargs are passed to estimate_switch_aware_bias_margin_for_design via
    add_bias_margins_to_sweep_df.
    """
    solver_kw = dict(solver_kwargs or {})
    solver_kw.update(legacy_solver_kwargs)
    margin_kw = dict(margin_kwargs or {})
    points = [(float(a), float(s)) for a, s in product(alpha_values, ell_s_values)]
    all_df = _evaluate_arbitrary_energy_matched_points_parallel(
        points,
        solver_kwargs=solver_kw,
        n_workers=n_workers,
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
        show_progress=show_progress,
        progress_desc="FOM design solve",
    )
    all_df = add_bias_margins_and_figure_of_merit(
        all_df,
        f_col=f_col,
        n_workers=margin_n_workers,
        parallel_backend=margin_parallel_backend,
        show_progress=show_progress,
        **margin_kw,
    )
    pass_df = all_df[all_df.get("passes_filter", False).astype(bool)].copy() if len(all_df) else pd.DataFrame()
    if len(pass_df) and f_col in pass_df.columns:
        pass_df = pass_df.sort_values(f_col, ascending=False).reset_index(drop=True)
    if return_all:
        return pass_df, all_df
    return pass_df


# Explicit aliases with descriptive names.
sweep_dcsfq_figure_of_merit_designs_parallel = sweep_dcsfq_designs_fom_parallel



def propose_fom_refinement_points(
    all_df: pd.DataFrame,
    alpha_bounds: Tuple[float, float],
    ell_s_bounds: Tuple[float, float],
    f_col: str = "F_merit",
    ndigits: int = 14,
    refine_quantile: float = 0.75,
    min_f_delta: float = 0.0,
    max_new_points: Optional[int] = None,
    include_boundary_edges: bool = True,
    pass_col: str = "passes_filter",
    criterion: str = "integral",
    threshold: str = "quantile",
    resolution: float = 0.0,
    noise_level: float = 0.0,
) -> List[Tuple[float, float]]:
    """
    Propose adaptive points from the scalar figure-of-merit field using the
    Adapt refine_scalar_field algorithm.

    The old DCSFQ implementation scored global Delaunay edges and inserted
    edge midpoints.  This function now follows Adapt more closely:

        for each simplex:
            half_delta_r = 0.5 * cdiff(mesh.points[simplex])
            p_new = mesh.points[vertex] + half_delta_r

    The refinement decision is made from directional changes around each
    simplex.  Coordinates are scaled before constructing the Delaunay mesh, so
    the refinement is not biased by the relative numerical ranges of alpha and
    ell_s.  Once the mesh becomes irregular, newly inserted points follow the
    local scalar-field gradients instead of remaining locked to the initial
    coarse grid structure.

    Failed designs should carry F=0.  Therefore the same scalar-field refinement
    naturally samples both sharp high-F gradients and pass/fail boundaries.  If
    include_boundary_edges=True, edges with different pass/fail status are also
    forced into the refinement set even if their absolute F contrast is small.

    Parameters retained for backward compatibility
    ----------------------------------------------
    refine_quantile:
        Used when threshold='quantile' to select the upper fraction of local
        simplex edge metrics.
    min_f_delta:
        Applied as noise_level unless noise_level is explicitly larger.
    criterion:
        Adapt metric: 'integral', 'integralsq', 'difference', 'slope', or
        'spikes'.  The default 'integral' follows Adapt and emphasizes both
        value change and local mesh size.  Use 'slope' for aggressive gradient
        tracking independent of edge length.
    threshold:
        Adapt threshold: 'mean', 'half', 'one_sigma', 'two_sigma', 'non_zero',
        or the DCSFQ extension 'quantile'.
    """
    if len(all_df) < 3 or f_col not in all_df.columns:
        return []

    df = all_df.drop_duplicates(subset=["alpha", "ell_s"]).reset_index(drop=True).copy()
    pts = df[["alpha", "ell_s"]].values.astype(float)
    f = pd.to_numeric(df[f_col], errors="coerce").fillna(0.0).values.astype(float)
    f = np.where(np.isfinite(f), f, 0.0)

    force_edge_mask = None
    if include_boundary_edges and pass_col in df.columns and len(df) >= 3:
        try:
            mesh, scaled, offsets, scales = _well_scaled_delaunay_mesh_2d(pts)
            pass_values = df[pass_col].astype(bool).values
            force_edge_mask = np.zeros((len(mesh.simplices), 3), dtype=bool)
            for i, simplex in enumerate(mesh.simplices):
                pv = pass_values[simplex]
                # Directional edge from vertex k to k+1 in the simplex order.
                force_edge_mask[i] = pv != np.roll(pv, -1)
        except Exception:
            force_edge_mask = None

    return propose_simplex_scalar_refinement_points(
        points=pts,
        values=f,
        alpha_bounds=alpha_bounds,
        ell_s_bounds=ell_s_bounds,
        ndigits=ndigits,
        criterion=criterion,
        threshold=threshold,
        refine_quantile=refine_quantile,
        resolution=resolution,
        noise_level=max(float(noise_level), float(min_f_delta)),
        max_new_points=max_new_points,
        force_edge_mask=force_edge_mask,
    )

def sweep_dcsfq_designs_fom_adaptive_parallel(
    alpha_values: Sequence[float],
    ell_s_values: Sequence[float],
    n_adapt_iterations: int = 4,
    max_new_points_per_iteration: Optional[int] = None,
    refine_quantile: float = 0.75,
    min_f_delta: float = 0.0,
    include_boundary_edges: bool = True,
    refine_criterion: str = "integral",
    refine_threshold: str = "quantile",
    refine_resolution: float = 0.0,
    refine_noise_level: float = 0.0,
    f_col: str = "F_merit",
    n_workers: Optional[int] = None,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    margin_n_workers: Optional[int] = None,
    margin_parallel_backend: str = "process",
    show_progress: bool = True,
    return_all: bool = True,
    solver_kwargs: Optional[Dict[str, Any]] = None,
    margin_kwargs: Optional[Dict[str, Any]] = None,
    adaptive_margin_kwargs: Optional[Dict[str, Any]] = None,
    final_margin_kwargs: Optional[Dict[str, Any]] = None,
    refine_final_margins: bool = False,
    final_refine_top_n: Optional[int] = None,
    final_margin_n_workers: Optional[int] = None,
    final_margin_parallel_backend: Optional[str] = None,
    **legacy_solver_kwargs: Any,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Adaptive figure-of-merit sweep over (alpha, ell_s).

    This complements the pass/fail adaptive sweep.  It refines where the scalar
    field

        F = eta_b_width**2 / (eta_b * eta_i_switch)

    changes rapidly.  Failed designs are assigned F=0, so the same scalar-field
    refinement also tends to refine the correct-operation boundary.

    Because computing eta_b_width is the expensive step, this function supports
    a two-stage workflow:

        adaptive_margin_kwargs : cheap margin settings used during adaptive refinement
        final_margin_kwargs    : accurate margin settings used after refinement
        refine_final_margins   : if True, recompute final margins/F after adaptation
        final_refine_top_n     : optionally recompute only the top-N designs by F

    If adaptive_margin_kwargs is omitted, margin_kwargs is used for the adaptive
    pass.  If final_margin_kwargs is omitted, margin_kwargs is used for the final
    pass.  The default margin backend for this FOM workflow is "process" because
    the margin calculation is CPU-bound.
    """
    solver_kw = dict(solver_kwargs or {})
    solver_kw.update(legacy_solver_kwargs)
    base_margin_kw = dict(margin_kwargs or {})
    margin_kw = dict(adaptive_margin_kwargs if adaptive_margin_kwargs is not None else base_margin_kw)
    final_margin_kw = dict(final_margin_kwargs if final_margin_kwargs is not None else base_margin_kw)
    alpha_values = np.asarray(alpha_values, dtype=float)
    ell_s_values = np.asarray(ell_s_values, dtype=float)
    alpha_bounds = (float(alpha_values.min()), float(alpha_values.max()))
    ell_s_bounds = (float(ell_s_values.min()), float(ell_s_values.max()))

    pass_df, all_df = sweep_dcsfq_designs_fom_parallel(
        alpha_values=alpha_values,
        ell_s_values=ell_s_values,
        n_workers=n_workers,
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
        margin_n_workers=margin_n_workers,
        margin_parallel_backend=margin_parallel_backend,
        show_progress=show_progress,
        return_all=True,
        f_col=f_col,
        solver_kwargs=solver_kw,
        margin_kwargs=margin_kw,
    )
    history: List[Dict[str, Any]] = [{
        "iteration": 0,
        "stage": "initial",
        "n_total_evaluated": len(all_df),
        "n_pass": int(all_df.get("passes_filter", False).astype(bool).sum()) if len(all_df) else 0,
        "n_positive_F": int((all_df[f_col] > 0).sum()) if f_col in all_df else 0,
        "F_max": float(np.nanmax(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
        "F_mean": float(np.nanmean(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
        "n_new_points": len(all_df),
    }]

    for it in range(1, int(n_adapt_iterations) + 1):
        new_points = propose_fom_refinement_points(
            all_df,
            alpha_bounds=alpha_bounds,
            ell_s_bounds=ell_s_bounds,
            f_col=f_col,
            refine_quantile=refine_quantile,
            min_f_delta=min_f_delta,
            max_new_points=max_new_points_per_iteration,
            include_boundary_edges=include_boundary_edges,
            criterion=refine_criterion,
            threshold=refine_threshold,
            resolution=refine_resolution,
            noise_level=refine_noise_level,
        )
        if not new_points:
            history.append({
                "iteration": it, "stage": "adaptive_fom", "n_total_evaluated": len(all_df),
                "n_pass": int(all_df.get("passes_filter", False).astype(bool).sum()) if len(all_df) else 0,
                "n_positive_F": int((all_df[f_col] > 0).sum()) if f_col in all_df else 0,
                "F_max": float(np.nanmax(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
                "F_mean": float(np.nanmean(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
                "n_new_points": 0,
            })
            break

        new_df = _evaluate_arbitrary_energy_matched_points_parallel(
            new_points,
            solver_kwargs=solver_kw,
            n_workers=n_workers,
            parallel_backend=parallel_backend,
            mp_start_method=mp_start_method,
            show_progress=show_progress,
            progress_desc=f"FOM adaptive solve {it}",
        )
        new_df = add_bias_margins_and_figure_of_merit(
            new_df,
            f_col=f_col,
            n_workers=margin_n_workers,
            parallel_backend=margin_parallel_backend,
            show_progress=show_progress,
            **margin_kw,
        )
        all_df = pd.concat([all_df, new_df], ignore_index=True)
        all_df = all_df.drop_duplicates(subset=["alpha", "ell_s"], keep="first").sort_values(["alpha", "ell_s"]).reset_index(drop=True)
        history.append({
            "iteration": it,
            "stage": "adaptive_fom",
            "n_total_evaluated": len(all_df),
            "n_pass": int(all_df.get("passes_filter", False).astype(bool).sum()) if len(all_df) else 0,
            "n_positive_F": int((all_df[f_col] > 0).sum()) if f_col in all_df else 0,
            "F_max": float(np.nanmax(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
            "F_mean": float(np.nanmean(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
            "n_new_points": len(new_df),
        })

    if refine_final_margins and len(all_df):
        final_backend = final_margin_parallel_backend or margin_parallel_backend
        final_workers = final_margin_n_workers if final_margin_n_workers is not None else margin_n_workers
        all_df = refine_figure_of_merit_margins(
            all_df,
            f_col=f_col,
            pass_col="passes_filter",
            top_n=final_refine_top_n,
            margin_kwargs=final_margin_kw,
            n_workers=final_workers,
            parallel_backend=final_backend,
            show_progress=show_progress,
        )
        history.append({
            "iteration": int(n_adapt_iterations) + 1,
            "stage": "final_margin_refine",
            "n_total_evaluated": len(all_df),
            "n_pass": int(all_df.get("passes_filter", False).astype(bool).sum()) if len(all_df) else 0,
            "n_positive_F": int((all_df[f_col] > 0).sum()) if f_col in all_df else 0,
            "F_max": float(np.nanmax(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
            "F_mean": float(np.nanmean(all_df[f_col])) if f_col in all_df and len(all_df) else np.nan,
            "n_new_points": 0,
            "final_refine_top_n": final_refine_top_n,
        })

    pass_df = all_df[all_df.get("passes_filter", False).astype(bool)].copy() if len(all_df) else pd.DataFrame()
    if len(pass_df) and f_col in pass_df.columns:
        pass_df = pass_df.sort_values(f_col, ascending=False).reset_index(drop=True)
    history_df = pd.DataFrame(history)
    if return_all:
        return pass_df, all_df, history_df
    return pass_df


# Explicit aliases with descriptive names.
sweep_dcsfq_figure_of_merit_designs_adaptive_parallel = sweep_dcsfq_designs_fom_adaptive_parallel


def contour_figure_of_merit(
    df: pd.DataFrame,
    all_sweep_df: Optional[pd.DataFrame] = None,
    f_col: str = "F_merit",
    masked: bool = True,
    levels: int = 25,
    triangle_valid_rule: str = "majority",
    title: Optional[str] = None,
    **kwargs: Any,
):
    """Convenience contour helper for the figure of merit."""
    if masked:
        return contour_masked_by_pass_fail(
            value_df=df,
            all_sweep_df=all_sweep_df if all_sweep_df is not None else df,
            z_col=f_col,
            levels=levels,
            triangle_valid_rule=triangle_valid_rule,
            title=title or r"$F=\eta_{b,\mathrm{width}}^2/(\eta_b\eta_{i,\mathrm{switch}})$",
            **kwargs,
        )
    return contour_metric(
        df,
        z_col=f_col,
        require_pass=False,
        levels=levels,
        title=title or "F merit",
        **kwargs,
    )


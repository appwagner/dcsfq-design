"""
dcsfq_dynamic_flow.py

Dynamic RCSJ pulse-count analysis for the DCSFQ circuit.

This module is intended to be used alongside dcsfq_design_flow_v4.py or the
newest static DCSFQ design-flow module. The static module produces:

    design      : dict with alpha, ell_s, ell_1, ell_2, eta_b, ...
    first_crit  : dict-like or pandas Series with phi_J1, phi_J2, phi_J3, eta_i

This dynamic module then integrates the normalized-time RCSJ ODE and classifies
whether the switched trajectory produces zero, one, multiple, or running SFQ
phase slips.

Normalized time convention:

    x = omega_c * t

where omega_c = 2*pi*Ic*R/Phi0 for the J1 reference junction.

The dimensionless dynamics depend on beta_c and Omega. omega_c is only needed
when translating a physical initial kick dphi/dt into normalized velocity.

Author: ChatGPT, generated for DCSFQ design-flow analysis.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from scipy.integrate import solve_ivp
from scipy.spatial import Delaunay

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

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp


PHI0 = 2.067833848e-15  # magnetic flux quantum, Wb
TWOPI = 2.0 * np.pi


# =============================================================================
# Process/unit helpers
# =============================================================================

def jc_A_per_cm2_to_A_per_m2(jc_A_per_cm2: float) -> float:
    """Convert critical-current density from A/cm^2 to A/m^2."""
    return float(jc_A_per_cm2) * 1e4


def c_density_fF_per_um2_to_F_per_m2(c_fF_per_um2: float) -> float:
    """Convert specific capacitance from fF/um^2 to F/m^2."""
    return float(c_fF_per_um2) * 1e-15 / 1e-12


def junction_area_from_Ic_Jc(Ic_A: float, Jc_A_per_m2: float) -> float:
    """Junction area from critical current and critical-current density."""
    if Ic_A <= 0:
        raise ValueError("Ic_A must be positive.")
    if Jc_A_per_m2 <= 0:
        raise ValueError("Jc_A_per_m2 must be positive.")
    return float(Ic_A) / float(Jc_A_per_m2)


def junction_capacitance_from_process(
    Ic_A: float,
    Jc_A_per_m2: float,
    Cspec_F_per_m2: float,
) -> float:
    """Junction capacitance from Ic, Jc, and specific capacitance."""
    if Cspec_F_per_m2 <= 0:
        raise ValueError("Cspec_F_per_m2 must be positive.")
    area_m2 = junction_area_from_Ic_Jc(Ic_A, Jc_A_per_m2)
    return float(Cspec_F_per_m2) * area_m2


def R_from_beta_Ic_C(beta_c: float, Ic_A: float, C_F: float) -> float:
    """
    R from beta_c, Ic, and C.

        beta_c = 2*pi*Ic*R^2*C/Phi0
    """
    if beta_c <= 0:
        raise ValueError("beta_c must be positive.")
    if Ic_A <= 0:
        raise ValueError("Ic_A must be positive.")
    if C_F <= 0:
        raise ValueError("C_F must be positive.")
    return np.sqrt(float(beta_c) * PHI0 / (TWOPI * float(Ic_A) * float(C_F)))


def omega_c_from_beta_Ic_C(beta_c: float, Ic_A: float, C_F: float) -> float:
    """
    omega_c from beta_c, Ic, and C.

        omega_c = 2*pi*Ic*R/Phi0
        beta_c  = 2*pi*Ic*R^2*C/Phi0

    Eliminating R gives:

        omega_c = sqrt(beta_c * 2*pi*Ic/(Phi0*C))
    """
    if beta_c <= 0:
        raise ValueError("beta_c must be positive.")
    if Ic_A <= 0:
        raise ValueError("Ic_A must be positive.")
    if C_F <= 0:
        raise ValueError("C_F must be positive.")
    return np.sqrt(float(beta_c) * TWOPI * float(Ic_A) / (PHI0 * float(C_F)))


def omega_c_from_process(
    beta_c: float,
    Ic_A: float,
    Jc_A_per_m2: float,
    Cspec_F_per_m2: float,
) -> Dict[str, float]:
    """
    Compute J1 capacitance, shunt resistance, and omega_c from process info.

    If C = Cspec * Ic/Jc, then Ic cancels out of omega_c:

        omega_c = sqrt(beta_c * 2*pi*Jc/(Phi0*Cspec))

    but Ic is still returned in the area and R calculation.
    """
    area_m2 = junction_area_from_Ic_Jc(Ic_A, Jc_A_per_m2)
    C_F = junction_capacitance_from_process(Ic_A, Jc_A_per_m2, Cspec_F_per_m2)
    R_ohm = R_from_beta_Ic_C(beta_c, Ic_A, C_F)
    omega_c = omega_c_from_beta_Ic_C(beta_c, Ic_A, C_F)
    return {
        "C_J1_F": C_F,
        "R_J1_ohm": R_ohm,
        "omega_c_rad_per_s": omega_c,
        "area_J1_m2": area_m2,
        "area_J1_um2": area_m2 / 1e-12,
    }


# =============================================================================
# Dynamic matrices and normalized ODE
# =============================================================================

def dcsfq_dynamic_matrices(
    design: Dict[str, float],
    beta_c: float,
    Omega: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build matrices for the normalized-time dynamic DCSFQ model.

    y = [phi1, phi2, phi3, v1, v2, v3]
    x = omega_c * t

    Dynamic current vector:

        eta_J = s(phi) + D phi' + M phi''

    Algebraic circuit constraints:

        B eta_J + Q phi - r = 0

    Parameters
    ----------
    beta_c : float
        Stewart-McCumber parameter referenced to J1.
    Omega : float
        R_J1 / R_J2. Positive physical shunts have Omega > 0.
    """
    if beta_c <= 0:
        raise ValueError("beta_c must be positive for the second-order ODE.")
    if Omega <= 0:
        raise ValueError("Omega must be positive.")

    alpha = float(design["alpha"])
    ell_s = float(design["ell_s"])
    ell_1 = float(design["ell_1"])
    ell_2 = float(design["ell_2"])

    if alpha <= 0 or ell_s <= 0 or ell_1 <= 0 or ell_2 <= 0:
        raise ValueError("alpha, ell_s, ell_1, and ell_2 must be positive.")

    B = np.array([
        [1.0, 1.0, 1.0],
        [0.0, -ell_s, 0.0],
        [ell_1, ell_1, -ell_2],
    ], dtype=float)

    Q = np.array([
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 0.0, -1.0],
    ], dtype=float)

    M = np.diag([
        beta_c,
        beta_c / alpha,
        beta_c,
    ]).astype(float)

    D = np.diag([
        1.0,
        Omega,
        1.0,
    ]).astype(float)

    return B, Q, M, D


def dcsfq_s_vector(phi: Sequence[float], design: Dict[str, float]) -> np.ndarray:
    """Josephson supercurrent vector in normalized units."""
    alpha = float(design["alpha"])
    phi = np.asarray(phi, dtype=float)
    return np.array([
        np.sin(phi[0]),
        np.sin(phi[1]) / alpha,
        np.sin(phi[2]),
    ], dtype=float)


def dcsfq_dynamic_rhs(
    x: float,
    y: np.ndarray,
    design: Dict[str, float],
    beta_c: float,
    Omega: float,
    eta_i: float,
    n_s: int = 0,
    n_main: int = 0,
) -> np.ndarray:
    """
    Normalized first-order ODE RHS.

    y = [phi1, phi2, phi3, v1, v2, v3]
    vj = d phi_j / d x, x = omega_c t

    Equations:
        B M phi'' + B D phi' + B s(phi) + Q phi - r = 0
    """
    phi = np.asarray(y[:3], dtype=float)
    v = np.asarray(y[3:], dtype=float)

    ell_s = float(design["ell_s"])
    eta_b = float(design["eta_b"])

    B, Q, M, D = dcsfq_dynamic_matrices(design, beta_c, Omega)

    r = np.array([
        eta_b,
        ell_s * float(eta_i) + TWOPI * int(n_s),
        TWOPI * int(n_main),
    ], dtype=float)

    s = dcsfq_s_vector(phi, design)

    A = B @ M
    rhs = -((B @ (D @ v + s)) + Q @ phi - r)
    a = np.linalg.solve(A, rhs)

    return np.concatenate([v, a])


# =============================================================================
# Critical state and initial condition helpers
# =============================================================================

def _get_value(obj: Union[Dict[str, Any], pd.Series], key: str) -> float:
    return float(obj[key])


def get_phi_critical_from_state(first_crit: Union[Dict[str, Any], pd.Series]) -> np.ndarray:
    """Return [phi_J1, phi_J2, phi_J3] from static critical-state row."""
    return np.array([
        _get_value(first_crit, "phi_J1"),
        _get_value(first_crit, "phi_J2"),
        _get_value(first_crit, "phi_J3"),
    ], dtype=float)


def get_eta_i_critical_from_state(first_crit: Union[Dict[str, Any], pd.Series]) -> float:
    """Return eta_i from static critical-state row."""
    return _get_value(first_crit, "eta_i")


def make_dynamic_initial_condition(
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    process: Optional[Dict[str, float]] = None,
    kick_mode: str = "normalized",
    kick_phi1: float = TWOPI,
    Ic_J1_A: Optional[float] = None,
    Jc_A_per_m2: Optional[float] = None,
    Cspec_F_per_m2: Optional[float] = None,
    kick_vector_normalized: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Construct initial condition y0 = [phi_c, v0].

    kick_mode = "normalized":
        kick_phi1 is d(phi1)/d(omega_c t), dimensionless.

    kick_mode = "physical":
        kick_phi1 is d(phi1)/dt in rad/s and is divided by omega_c.
        Requires process info.

    kick_vector_normalized:
        Optional full normalized velocity vector [v1, v2, v3]. If provided,
        it overrides kick_phi1 for kick_mode="normalized".
    """
    phi0 = get_phi_critical_from_state(first_crit)
    v0 = np.zeros(3, dtype=float)
    info: Dict[str, float] = {}

    if kick_mode == "normalized":
        if kick_vector_normalized is not None:
            kv = np.asarray(kick_vector_normalized, dtype=float)
            if kv.shape != (3,):
                raise ValueError("kick_vector_normalized must have shape (3,).")
            v0[:] = kv
        else:
            v0[0] = float(kick_phi1)
        info["omega_c_rad_per_s"] = np.nan
        info["kick_phi1_normalized"] = float(v0[0])

    elif kick_mode == "physical":
        if process is not None:
            Ic_J1_A = process["Ic_J1_A"]
            Jc_A_per_m2 = process["Jc_A_per_m2"]
            Cspec_F_per_m2 = process["Cspec_F_per_m2"]

        if Ic_J1_A is None or Jc_A_per_m2 is None or Cspec_F_per_m2 is None:
            raise ValueError(
                "Physical kick mode requires Ic_J1_A, Jc_A_per_m2, and Cspec_F_per_m2."
            )

        proc = omega_c_from_process(
            beta_c=beta_c,
            Ic_A=float(Ic_J1_A),
            Jc_A_per_m2=float(Jc_A_per_m2),
            Cspec_F_per_m2=float(Cspec_F_per_m2),
        )
        omega_c = proc["omega_c_rad_per_s"]
        v0[0] = float(kick_phi1) / omega_c
        info.update(proc)
        info["kick_phi1_physical_rad_per_s"] = float(kick_phi1)
        info["kick_phi1_normalized"] = float(v0[0])

    else:
        raise ValueError("kick_mode must be 'normalized' or 'physical'.")

    y0 = np.concatenate([phi0, v0])
    return y0, info


# =============================================================================
# Pulse counting and classification
# =============================================================================

def count_phase_slips_from_final(
    phi_final: Sequence[float],
    phi_initial: Sequence[float],
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Integer net phase slips from final phase change.

    This intentionally uses threshold counting rather than rounding.  A final
    phase advance of 0.76*2*pi is not an emitted SFQ pulse, even though it
    would round to one.  Positive advances are counted with floor; negative
    advances are counted with ceil so small ringing around zero is not counted
    as a slip.
    """
    phi_final = np.asarray(phi_final, dtype=float)
    phi_initial = np.asarray(phi_initial, dtype=float)
    dphi = phi_final - phi_initial
    out = np.zeros_like(dphi, dtype=int)
    pos = dphi >= 0
    out[pos] = np.floor((dphi[pos] + eps) / TWOPI).astype(int)
    out[~pos] = np.ceil((dphi[~pos] - eps) / TWOPI).astype(int)
    return out


def count_positive_threshold_crossings(
    phi_series: np.ndarray,
    phi_initial: Sequence[float],
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Count the maximum positive 2*pi thresholds crossed by each junction phase.

    This is more conservative than net phase count when a trajectory rings back.
    """
    phi_series = np.asarray(phi_series, dtype=float)
    phi_initial = np.asarray(phi_initial, dtype=float)
    counts = []
    for j in range(3):
        d = phi_series[:, j] - phi_initial[j]
        counts.append(int(np.floor((np.max(d) + eps) / TWOPI)))
    return np.array(counts, dtype=int)


def classify_dynamic_solution(
    sol: Any,
    first_crit: Union[Dict[str, Any], pd.Series],
    velocity_tol: float = 1e-3,
    phase_tol: float = 0.25,
    target_pulses: int = 1,
) -> Dict[str, Any]:
    """
    Classify a dynamic trajectory by phase-slip counts and final relaxation.

    Strict single-SFQ reset criterion:
        - all three junctions net-slip exactly target_pulses times,
        - all three junctions cross at most target_pulses thresholds,
        - final velocity is small,
        - final phase is near phi_c + 2*pi*target_pulses*[1,1,1].

    J1-only criterion:
        - J1 net and max pulse count are target_pulses,
        - final velocity is small.
    """
    phi_initial = get_phi_critical_from_state(first_crit)

    y_final = sol.y[:, -1]
    phi_final = y_final[:3]
    v_final = y_final[3:]
    phi_t = sol.y[:3, :].T

    net_pulses = count_phase_slips_from_final(phi_final, phi_initial)
    max_crossings = count_positive_threshold_crossings(phi_t, phi_initial)

    target_phi = phi_initial + target_pulses * TWOPI * np.ones(3)
    final_phase_error = phi_final - target_phi

    velocity_norm = float(np.linalg.norm(v_final))
    phase_error_norm = float(np.linalg.norm(final_phase_error))

    relaxed = velocity_norm < velocity_tol
    near_target = phase_error_norm < phase_tol

    single_sfq_strict = (
        relaxed
        and near_target
        and bool(np.all(net_pulses == target_pulses))
        and bool(np.all(max_crossings == target_pulses))
    )

    single_sfq_J1_only = (
        relaxed
        and int(net_pulses[0]) == target_pulses
        and int(max_crossings[0]) == target_pulses
    )

    running_or_not_relaxed = not relaxed

    return {
        "success_solver": bool(sol.success),
        "message": str(sol.message),

        "n_pulses_J1_net": int(net_pulses[0]),
        "n_pulses_J2_net": int(net_pulses[1]),
        "n_pulses_J3_net": int(net_pulses[2]),

        "n_pulses_J1_max": int(max_crossings[0]),
        "n_pulses_J2_max": int(max_crossings[1]),
        "n_pulses_J3_max": int(max_crossings[2]),

        "single_sfq_strict": bool(single_sfq_strict),
        "single_sfq_J1_only": bool(single_sfq_J1_only),
        "relaxed": bool(relaxed),
        "near_target": bool(near_target),
        "running_or_not_relaxed": bool(running_or_not_relaxed),

        "velocity_norm_final": velocity_norm,
        "phase_error_norm_final": phase_error_norm,

        "phi1_final": float(phi_final[0]),
        "phi2_final": float(phi_final[1]),
        "phi3_final": float(phi_final[2]),

        "v1_final": float(v_final[0]),
        "v2_final": float(v_final[1]),
        "v3_final": float(v_final[2]),

        "t_final_normalized": float(sol.t[-1]),
    }


# =============================================================================
# Single simulation and sweep
# =============================================================================

def simulate_dcsfq_dynamic_pulse(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    Omega: float,
    eta_i: Optional[float] = None,
    input_overdrive: float = 1.0,
    x_max: float = 200.0,
    max_step: float = 0.05,
    method: str = "Radau",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    kick_mode: str = "normalized",
    kick_phi1: float = TWOPI,
    kick_vector_normalized: Optional[Sequence[float]] = None,
    process: Optional[Dict[str, float]] = None,
    Ic_J1_A: Optional[float] = None,
    Jc_A_per_m2: Optional[float] = None,
    Cspec_F_per_m2: Optional[float] = None,
    velocity_tol: float = 1e-3,
    phase_tol: float = 0.25,
    target_pulses: int = 1,
    n_s: int = 0,
    n_main: int = 0,
    dense_output: bool = False,
) -> Tuple[Dict[str, Any], Any]:
    """
    Integrate the normalized DCSFQ dynamics and classify the pulse count.

    Parameters
    ----------
    design : dict
        Static design dictionary from dcsfq_design_flow_v4 or equivalent.
    first_crit : dict-like or pandas Series
        Static critical state with phi_J1, phi_J2, phi_J3, eta_i.
    beta_c, Omega : float
        Dynamic parameters.
    eta_i : float, optional
        Input current during the dynamic simulation. If omitted, uses
        first_crit['eta_i'] * input_overdrive.
    kick_mode : {'normalized', 'physical'}
        Whether kick_phi1 is dimensionless dphi/dx or physical dphi/dt.
    """
    if eta_i is None:
        eta_i = get_eta_i_critical_from_state(first_crit) * float(input_overdrive)

    y0, kick_info = make_dynamic_initial_condition(
        first_crit=first_crit,
        beta_c=beta_c,
        process=process,
        kick_mode=kick_mode,
        kick_phi1=kick_phi1,
        kick_vector_normalized=kick_vector_normalized,
        Ic_J1_A=Ic_J1_A,
        Jc_A_per_m2=Jc_A_per_m2,
        Cspec_F_per_m2=Cspec_F_per_m2,
    )

    def rhs(x: float, y: np.ndarray) -> np.ndarray:
        return dcsfq_dynamic_rhs(
            x=x,
            y=y,
            design=design,
            beta_c=beta_c,
            Omega=Omega,
            eta_i=eta_i,
            n_s=n_s,
            n_main=n_main,
        )

    sol = solve_ivp(
        rhs,
        t_span=(0.0, float(x_max)),
        y0=y0,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        dense_output=dense_output,
    )

    result = classify_dynamic_solution(
        sol=sol,
        first_crit=first_crit,
        velocity_tol=velocity_tol,
        phase_tol=phase_tol,
        target_pulses=target_pulses,
    )

    result.update({
        "beta_c": float(beta_c),
        "Omega": float(Omega),
        "eta_i": float(eta_i),
        "input_overdrive": float(input_overdrive),
        "x_max": float(x_max),
        "max_step": float(max_step),
        "method": method,
        "kick_mode": kick_mode,
        "target_pulses": int(target_pulses),
    })
    result.update(kick_info)

    return result, sol


def _simulate_one_beta_omega_task(args: Tuple[Any, ...]) -> Dict[str, Any]:
    design, first_crit, beta_c, Omega, sim_kwargs = args
    try:
        result, _ = simulate_dcsfq_dynamic_pulse(
            design=design,
            first_crit=first_crit,
            beta_c=beta_c,
            Omega=Omega,
            **sim_kwargs,
        )
        result["simulation_failed"] = False
        result["fail_reason"] = None
        return result
    except Exception as e:
        return {
            "beta_c": float(beta_c),
            "Omega": float(Omega),
            "simulation_failed": True,
            "fail_reason": f"{type(e).__name__}: {e}",
            "n_pulses_J1_net": np.nan,
            "n_pulses_J2_net": np.nan,
            "n_pulses_J3_net": np.nan,
            "n_pulses_J1_max": np.nan,
            "n_pulses_J2_max": np.nan,
            "n_pulses_J3_max": np.nan,
            "single_sfq_strict": False,
            "single_sfq_J1_only": False,
            "relaxed": False,
            "near_target": False,
            "running_or_not_relaxed": True,
        }


def sweep_beta_omega_dynamic(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_values: Sequence[float],
    Omega_values: Sequence[float],
    n_workers: int = 1,
    show_progress: bool = True,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    **sim_kwargs: Any,
) -> pd.DataFrame:
    """Grid sweep over beta_c and Omega."""
    tasks = [
        (design, first_crit, float(beta), float(Omega), sim_kwargs)
        for beta in beta_values
        for Omega in Omega_values
    ]
    rows: List[Dict[str, Any]] = []

    if n_workers == 1:
        iterator = tasks
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(tasks), desc="Dynamic sweep")
        for task in iterator:
            rows.append(_simulate_one_beta_omega_task(task))
    else:
        if parallel_backend not in {"process", "thread"}:
            raise ValueError("parallel_backend must be 'process' or 'thread'.")
        if parallel_backend == "process":
            if mp_start_method is not None:
                ctx = mp.get_context(mp_start_method)
                executor_cm = ProcessPoolExecutor(max_workers=int(n_workers), mp_context=ctx)
            else:
                executor_cm = ProcessPoolExecutor(max_workers=int(n_workers))
        else:
            executor_cm = ThreadPoolExecutor(max_workers=int(n_workers))
        with executor_cm as executor:
            futures = [executor.submit(_simulate_one_beta_omega_task, task) for task in tasks]
            iterator = as_completed(futures)
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(futures), desc="Dynamic sweep")
            for fut in iterator:
                rows.append(fut.result())

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(["beta_c", "Omega"]).reset_index(drop=True)
        # Add plotting convenience columns.
        for col in ["single_sfq_strict", "single_sfq_J1_only", "relaxed", "near_target"]:
            if col in df.columns:
                df[col + "_float"] = df[col].astype(float)
    return df


# =============================================================================
# Adaptive beta/Omega sweep
# =============================================================================

def _point_key_2d(beta_c: float, Omega: float, ndigits: int = 14) -> Tuple[float, float]:
    return (round(float(beta_c), ndigits), round(float(Omega), ndigits))


def _scaled_points_2d(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    spans = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (points - mins) / spans, mins, spans


def _unique_edges_from_delaunay(points: np.ndarray) -> List[Tuple[int, int]]:
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return []
    scaled, _, _ = _scaled_points_2d(points)
    try:
        mesh = Delaunay(scaled, qhull_options="QJ")
    except Exception:
        return []
    edges = set()
    for simplex in mesh.simplices:
        for i, j in [(0, 1), (1, 2), (2, 0)]:
            a = int(simplex[i])
            b = int(simplex[j])
            if a > b:
                a, b = b, a
            edges.add((a, b))
    return sorted(edges)


def propose_beta_omega_boundary_refinement_points(
    dyn_df: pd.DataFrame,
    pass_col: str = "single_sfq_strict",
    beta_bounds: Optional[Tuple[float, float]] = None,
    Omega_bounds: Optional[Tuple[float, float]] = None,
    ndigits: int = 14,
) -> List[Tuple[float, float]]:
    """
    Propose midpoint refinements along Delaunay edges where pass_col changes.
    """
    df = dyn_df.drop_duplicates(subset=["beta_c", "Omega"]).copy().reset_index(drop=True)
    if len(df) < 3 or pass_col not in df.columns:
        return []

    points = df[["beta_c", "Omega"]].values
    passes = df[pass_col].astype(bool).values
    edges = _unique_edges_from_delaunay(points)

    existing = {_point_key_2d(r.beta_c, r.Omega, ndigits=ndigits) for r in df.itertuples(index=False)}
    new_points: List[Tuple[float, float]] = []

    for i, j in edges:
        if passes[i] == passes[j]:
            continue
        beta_mid = 0.5 * (points[i, 0] + points[j, 0])
        Omega_mid = 0.5 * (points[i, 1] + points[j, 1])
        if beta_bounds is not None and not (beta_bounds[0] <= beta_mid <= beta_bounds[1]):
            continue
        if Omega_bounds is not None and not (Omega_bounds[0] <= Omega_mid <= Omega_bounds[1]):
            continue
        key = _point_key_2d(beta_mid, Omega_mid, ndigits=ndigits)
        if key in existing:
            continue
        existing.add(key)
        new_points.append((float(beta_mid), float(Omega_mid)))

    return new_points


def sweep_beta_omega_dynamic_adaptive(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_values: Sequence[float],
    Omega_values: Sequence[float],
    pass_col: str = "single_sfq_strict",
    n_adapt_iterations: int = 4,
    max_new_points_per_iteration: Optional[int] = None,
    n_workers: int = 1,
    show_progress: bool = True,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    **sim_kwargs: Any,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Adaptive beta/Omega sweep.

    Starts from a coarse grid, then refines Delaunay edges where pass_col changes.

    Returns
    -------
    dyn_df : pd.DataFrame
        All evaluated dynamic points.
    history_df : pd.DataFrame
        Per-iteration counts.
    """
    beta_values = np.asarray(beta_values, dtype=float)
    Omega_values = np.asarray(Omega_values, dtype=float)
    beta_bounds = (float(np.min(beta_values)), float(np.max(beta_values)))
    Omega_bounds = (float(np.min(Omega_values)), float(np.max(Omega_values)))

    dyn_df = sweep_beta_omega_dynamic(
        design=design,
        first_crit=first_crit,
        beta_values=beta_values,
        Omega_values=Omega_values,
        n_workers=n_workers,
        show_progress=show_progress,
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
        **sim_kwargs,
    )

    history = [{
        "iteration": 0,
        "stage": "initial",
        "n_total_evaluated": len(dyn_df),
        "n_pass": int(dyn_df.get(pass_col, pd.Series(dtype=bool)).astype(bool).sum()) if pass_col in dyn_df else 0,
        "n_new_points": len(dyn_df),
    }]

    for iteration in range(1, int(n_adapt_iterations) + 1):
        new_points = propose_beta_omega_boundary_refinement_points(
            dyn_df=dyn_df,
            pass_col=pass_col,
            beta_bounds=beta_bounds,
            Omega_bounds=Omega_bounds,
        )
        if max_new_points_per_iteration is not None and len(new_points) > max_new_points_per_iteration:
            new_points = new_points[:int(max_new_points_per_iteration)]

        if len(new_points) == 0:
            history.append({
                "iteration": iteration,
                "stage": "adaptive",
                "n_total_evaluated": len(dyn_df),
                "n_pass": int(dyn_df[pass_col].astype(bool).sum()) if pass_col in dyn_df else 0,
                "n_new_points": 0,
            })
            break

        beta_new = [p[0] for p in new_points]
        Omega_new = [p[1] for p in new_points]

        # Evaluate new points directly rather than full product.
        tasks = [
            (design, first_crit, b, o, sim_kwargs)
            for b, o in new_points
        ]
        rows: List[Dict[str, Any]] = []
        if n_workers == 1:
            iterator = tasks
            if show_progress and tqdm is not None:
                iterator = tqdm(iterator, total=len(tasks), desc=f"Adaptive dynamic sweep {iteration}")
            for task in iterator:
                rows.append(_simulate_one_beta_omega_task(task))
        else:
            with ThreadPoolExecutor(max_workers=int(n_workers)) as executor:
                futures = [executor.submit(_simulate_one_beta_omega_task, task) for task in tasks]
                iterator = as_completed(futures)
                if show_progress and tqdm is not None:
                    iterator = tqdm(iterator, total=len(futures), desc=f"Adaptive dynamic sweep {iteration}")
                for fut in iterator:
                    rows.append(fut.result())

        new_df = pd.DataFrame(rows)
        if len(new_df) > 0:
            for col in ["single_sfq_strict", "single_sfq_J1_only", "relaxed", "near_target"]:
                if col in new_df.columns:
                    new_df[col + "_float"] = new_df[col].astype(float)

        dyn_df = pd.concat([dyn_df, new_df], ignore_index=True)
        dyn_df = dyn_df.drop_duplicates(subset=["beta_c", "Omega"], keep="first").reset_index(drop=True)
        dyn_df = dyn_df.sort_values(["beta_c", "Omega"]).reset_index(drop=True)

        history.append({
            "iteration": iteration,
            "stage": "adaptive",
            "n_total_evaluated": len(dyn_df),
            "n_pass": int(dyn_df[pass_col].astype(bool).sum()) if pass_col in dyn_df else 0,
            "n_new_points": len(new_df),
        })

    history_df = pd.DataFrame(history)
    return dyn_df, history_df


# =============================================================================
# Plotting helpers
# =============================================================================

def contour_beta_omega(
    dyn_df: pd.DataFrame,
    z_col: str = "n_pulses_J1_max",
    levels: Optional[Sequence[float]] = None,
    show_points: bool = True,
    title: Optional[str] = None,
    ax: Optional[Any] = None,
):
    """Triangulated contour plot over beta_c and Omega."""
    if plt is None or mtri is None:
        raise ImportError("matplotlib is required for plotting.")

    plot_df = dyn_df.copy()
    plot_df = plot_df[np.isfinite(plot_df[z_col])].copy()
    if len(plot_df) < 3:
        raise ValueError("Not enough valid points to contour.")

    x = plot_df["beta_c"].values
    y = plot_df["Omega"].values
    z = plot_df[z_col].values
    tri = mtri.Triangulation(x, y)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure

    if levels is None:
        zmin = np.nanmin(z)
        zmax = np.nanmax(z)
        levels = np.arange(np.floor(zmin) - 0.5, np.ceil(zmax) + 1.5, 1.0)

    cf = ax.tricontourf(tri, z, levels=levels)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(z_col)

    if show_points:
        ax.scatter(x, y, s=10)

    ax.set_xlabel(r"$\beta_c$")
    ax.set_ylabel(r"$\Omega=R_{J1}/R_{J2}$")
    ax.set_title(title if title is not None else z_col)
    fig.tight_layout()
    return fig, ax


def plot_dynamic_phases(sol: Any, first_crit: Union[Dict[str, Any], pd.Series], ax: Optional[Any] = None):
    """Plot phase advances normalized by 2*pi."""
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")
    phi0 = get_phi_critical_from_state(first_crit)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    labels = [r"$\Delta\phi_1/2\pi$", r"$\Delta\phi_2/2\pi$", r"$\Delta\phi_3/2\pi$"]
    for j in range(3):
        ax.plot(sol.t, (sol.y[j, :] - phi0[j]) / TWOPI, label=labels[j])
    ax.axhline(1.0, linewidth=0.8)
    ax.set_xlabel(r"normalized time $x=\omega_c t$")
    ax.set_ylabel(r"phase advance / $2\pi$")
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_dynamic_velocities(sol: Any, ax: Optional[Any] = None):
    """Plot normalized phase velocities dphi/dx."""
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    labels = [r"$\phi_1'$", r"$\phi_2'$", r"$\phi_3'$"]
    for j in range(3):
        ax.plot(sol.t, sol.y[3 + j, :], label=labels[j])
    ax.set_xlabel(r"normalized time $x=\omega_c t$")
    ax.set_ylabel(r"normalized phase velocity")
    ax.legend()
    fig.tight_layout()
    return fig, ax


# =============================================================================
# Linearized stability helper, useful for diagnostics
# =============================================================================

def linearized_K_matrix(design: Dict[str, float], phi_c: Sequence[float]) -> np.ndarray:
    """Return K = H + B^{-1}Q at a critical/final state."""
    alpha = float(design["alpha"])
    B, Q, _, _ = dcsfq_dynamic_matrices(design, beta_c=1.0, Omega=1.0)
    phi_c = np.asarray(phi_c, dtype=float)
    H = np.diag([
        np.cos(phi_c[0]),
        np.cos(phi_c[1]) / alpha,
        np.cos(phi_c[2]),
    ])
    return H + np.linalg.solve(B, Q)


def linearized_eigenvalues(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    Omega: float,
) -> np.ndarray:
    """
    Compute six eigenvalues of the linearized normalized system about the
    2*pi-shifted final state. The linearization is identical to phi_c because
    sine/cosine are 2*pi periodic.
    """
    phi_c = get_phi_critical_from_state(first_crit)
    B, Q, M, D = dcsfq_dynamic_matrices(design, beta_c, Omega)
    K = linearized_K_matrix(design, phi_c)

    # First-order state matrix for M delta'' + D delta' + K delta = 0.
    Z = np.zeros((3, 3))
    I = np.eye(3)
    Minv = np.linalg.inv(M)
    A = np.block([
        [Z, I],
        [-Minv @ K, -Minv @ D],
    ])
    return np.linalg.eigvals(A)


def linear_stability_summary(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    Omega: float,
) -> Dict[str, Any]:
    eig = linearized_eigenvalues(design, first_crit, beta_c, Omega)
    return {
        "beta_c": float(beta_c),
        "Omega": float(Omega),
        "max_real_lambda": float(np.max(np.real(eig))),
        "stable_linear": bool(np.max(np.real(eig)) < 0),
        "eigenvalues": eig,
    }


# =============================================================================
# Additional diagnostics for basin/switching investigations
# =============================================================================

def make_normalized_kick_vector(mode: str = "j1", magnitude: float = TWOPI) -> np.ndarray:
    """
    Convenience helper for normalized initial velocity vectors.

    mode="j1" gives [magnitude, 0, 0].
    mode="common" gives [magnitude, magnitude, magnitude].
    mode="j3" gives [0, 0, magnitude].

    The common-mode kick is often a useful diagnostic because the intended
    one-SFQ reset state differs from the threshold state by 2*pi on all three
    phases.  If a J1-only kick fails but a common-mode kick succeeds, the ODE
    has not stalled; the initial condition is simply outside the desired basin
    of attraction.
    """
    mode = str(mode).lower()
    if mode in {"j1", "phi1"}:
        return np.array([magnitude, 0.0, 0.0], dtype=float)
    if mode in {"j2", "phi2"}:
        return np.array([0.0, magnitude, 0.0], dtype=float)
    if mode in {"j3", "phi3"}:
        return np.array([0.0, 0.0, magnitude], dtype=float)
    if mode in {"common", "all"}:
        return np.array([magnitude, magnitude, magnitude], dtype=float)
    raise ValueError("mode must be 'j1', 'j2', 'j3', or 'common'.")


def scan_kick_magnitude(
    design: Dict[str, float],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    Omega: float,
    kick_values: Sequence[float],
    kick_mode_vector: str = "j1",
    criterion: str = "single_sfq_strict",
    **sim_kwargs: Any,
) -> pd.DataFrame:
    """
    Sweep normalized kick magnitude for a fixed design and dynamic parameter set.

    This is useful for diagnosing apparent solver failures.  If the final phases
    settle to a fractional phase-advance state for small kicks and to the
    desired one-pulse state for larger kicks, the simulation is resolving a basin
    boundary rather than stalling numerically.
    """
    rows = []
    for kval in kick_values:
        kv = make_normalized_kick_vector(kick_mode_vector, float(kval))
        result, _ = simulate_dcsfq_dynamic_pulse(
            design=design,
            first_crit=first_crit,
            beta_c=beta_c,
            Omega=Omega,
            kick_mode="normalized",
            kick_vector_normalized=kv,
            **sim_kwargs,
        )
        result["kick_magnitude"] = float(kval)
        result["kick_mode_vector"] = kick_mode_vector
        result["passes_selected_criterion"] = bool(result.get(criterion, False))
        rows.append(result)
    return pd.DataFrame(rows)


def summarize_final_phase_advance(sol: Any, first_crit: Union[Dict[str, Any], pd.Series]) -> Dict[str, Any]:
    """Return final and maximum phase advances in units of 2*pi."""
    phi0 = get_phi_critical_from_state(first_crit)
    phi_t = sol.y[:3, :].T
    final_adv = (sol.y[:3, -1] - phi0) / TWOPI
    max_adv = np.max(phi_t - phi0, axis=0) / TWOPI
    return {
        "final_adv_J1": float(final_adv[0]),
        "final_adv_J2": float(final_adv[1]),
        "final_adv_J3": float(final_adv[2]),
        "max_adv_J1": float(max_adv[0]),
        "max_adv_J2": float(max_adv[1]),
        "max_adv_J3": float(max_adv[2]),
    }


__all__ = [name for name in globals() if not name.startswith("_")]


# =============================================================================
# Ramp-driven input simulations
# =============================================================================


def get_phi_from_state(state: Union[Dict[str, Any], pd.Series]) -> np.ndarray:
    """Return [phi_J1, phi_J2, phi_J3] from a static state row/dict."""
    return np.array([
        _get_value(state, "phi_J1"),
        _get_value(state, "phi_J2"),
        _get_value(state, "phi_J3"),
    ], dtype=float)


def make_zero_velocity_initial_condition(
    state: Union[Dict[str, Any], pd.Series],
) -> np.ndarray:
    """
    Initial condition for a ramp-driven transient:

        y0 = [phi_static, 0, 0, 0]

    This is the appropriate model for a slowly/current-ramped WRspice-style
    experiment where the circuit starts from the zero-input static state.
    """
    phi0 = get_phi_from_state(state)
    v0 = np.zeros(3, dtype=float)
    return np.concatenate([phi0, v0])


def eta_i_ramp_hold_profile(
    x: float,
    eta_i_c: float,
    overload_factor: float = 1.05,
    x_to_threshold: float = 1.0,
    eta_i_initial: float = 0.0,
) -> float:
    """
    Piecewise-linear ramp-and-hold input profile in normalized time x=omega_c t.

    The input current ramps from eta_i_initial to eta_i_c in x_to_threshold.
    It then continues at the same slope until it reaches:

        eta_i_final = overload_factor * eta_i_c

    and is held constant thereafter.

    For the common case eta_i_initial=0 and x_to_threshold=1:

        eta_i(x) = eta_i_c * x,                         0 <= x <= overload_factor
                 = overload_factor * eta_i_c,           x >= overload_factor

    Parameters
    ----------
    x : float
        Normalized time x = omega_c t.
    eta_i_c : float
        Static critical input current.
    overload_factor : float
        Final held value relative to eta_i_c. Usually >= 1.
    x_to_threshold : float
        Normalized time to reach eta_i_c. For a physical ramp that reaches
        threshold in time 1/omega_c, use x_to_threshold=1.
    eta_i_initial : float
        Starting input current, normally zero.
    """
    if x_to_threshold <= 0:
        raise ValueError("x_to_threshold must be positive.")
    if overload_factor < 1.0:
        raise ValueError("overload_factor should be >= 1 for threshold-plus-overdrive ramps.")

    eta_i_c = float(eta_i_c)
    eta_i_initial = float(eta_i_initial)
    eta_i_final = float(overload_factor) * eta_i_c

    slope = (eta_i_c - eta_i_initial) / float(x_to_threshold)
    if abs(slope) < 1e-30:
        return eta_i_final

    x_hold = (eta_i_final - eta_i_initial) / slope

    if x <= 0:
        return eta_i_initial
    if x < x_hold:
        return eta_i_initial + slope * x
    return eta_i_final


def eta_i_ramp_hold_profile_array(
    x: Sequence[float],
    eta_i_c: float,
    overload_factor: float = 1.05,
    x_to_threshold: float = 1.0,
    eta_i_initial: float = 0.0,
) -> np.ndarray:
    """Vectorized version of eta_i_ramp_hold_profile for plotting."""
    x_arr = np.asarray(x, dtype=float)
    return np.array([
        eta_i_ramp_hold_profile(
            xx,
            eta_i_c=eta_i_c,
            overload_factor=overload_factor,
            x_to_threshold=x_to_threshold,
            eta_i_initial=eta_i_initial,
        )
        for xx in x_arr
    ], dtype=float)


def dcsfq_dynamic_rhs_eta_func(
    x: float,
    y: np.ndarray,
    design: Dict[str, float],
    beta_c: float,
    Omega: float,
    eta_i_func: Callable[[float], float],
    n_s: int = 0,
    n_main: int = 0,
) -> np.ndarray:
    """
    Normalized first-order ODE RHS with a time-dependent input current.

    eta_i_func receives normalized time x=omega_c*t and returns eta_i(x).
    """
    eta_i_x = float(eta_i_func(float(x)))
    return dcsfq_dynamic_rhs(
        x=x,
        y=y,
        design=design,
        beta_c=beta_c,
        Omega=Omega,
        eta_i=eta_i_x,
        n_s=n_s,
        n_main=n_main,
    )


def classify_dynamic_solution_from_initial_phi(
    sol: Any,
    phi_initial: Sequence[float],
    velocity_tol: float = 1e-3,
    target_pulses: int = 1,
    target_final_phi: Optional[Sequence[float]] = None,
    phase_tol: float = 0.25,
) -> Dict[str, Any]:
    """
    Classify a dynamic trajectory using an arbitrary initial phase vector.

    This is more appropriate for ramp simulations than classify_dynamic_solution,
    because ramp simulations start at the zero-input static state rather than
    at the threshold state.

    If target_final_phi is supplied, near_target and phase_error_norm_final are
    computed relative to that vector. If it is omitted, these fields are set
    using the simple shifted target phi_initial + 2*pi*target_pulses*[1,1,1].
    The pulse counts are always computed relative to phi_initial.
    """
    phi_initial = np.asarray(phi_initial, dtype=float)

    y_final = sol.y[:, -1]
    phi_final = np.asarray(y_final[:3], dtype=float)
    v_final = np.asarray(y_final[3:], dtype=float)
    phi_t = sol.y[:3, :].T

    net_pulses = count_phase_slips_from_final(phi_final, phi_initial)
    max_crossings = count_positive_threshold_crossings(phi_t, phi_initial)

    if target_final_phi is None:
        target_phi = phi_initial + target_pulses * TWOPI * np.ones(3)
    else:
        target_phi = np.asarray(target_final_phi, dtype=float)
        if target_phi.shape != (3,):
            raise ValueError("target_final_phi must have shape (3,).")

    final_phase_error = phi_final - target_phi
    velocity_norm = float(np.linalg.norm(v_final))
    phase_error_norm = float(np.linalg.norm(final_phase_error))

    relaxed = velocity_norm < velocity_tol
    near_target = phase_error_norm < phase_tol

    single_sfq_strict = (
        relaxed
        and bool(np.all(net_pulses == target_pulses))
        and bool(np.all(max_crossings == target_pulses))
        and near_target
    )

    # This is often the most useful output criterion for ramp-driven DCSFQ
    # behavior: the output/switching junction J1 emitted exactly one pulse and
    # the circuit did not remain in a running state.
    single_sfq_J1_only = (
        relaxed
        and int(net_pulses[0]) == target_pulses
        and int(max_crossings[0]) == target_pulses
    )

    return {
        "success_solver": bool(sol.success),
        "message": str(sol.message),

        "n_pulses_J1_net": int(net_pulses[0]),
        "n_pulses_J2_net": int(net_pulses[1]),
        "n_pulses_J3_net": int(net_pulses[2]),

        "n_pulses_J1_max": int(max_crossings[0]),
        "n_pulses_J2_max": int(max_crossings[1]),
        "n_pulses_J3_max": int(max_crossings[2]),

        "single_sfq_strict": bool(single_sfq_strict),
        "single_sfq_J1_only": bool(single_sfq_J1_only),
        "relaxed": bool(relaxed),
        "near_target": bool(near_target),
        "running_or_not_relaxed": bool(not relaxed),

        "velocity_norm_final": velocity_norm,
        "phase_error_norm_final": phase_error_norm,

        "phi1_final": float(phi_final[0]),
        "phi2_final": float(phi_final[1]),
        "phi3_final": float(phi_final[2]),

        "v1_final": float(v_final[0]),
        "v2_final": float(v_final[1]),
        "v3_final": float(v_final[2]),

        "t_final_normalized": float(sol.t[-1]),
    }


def simulate_dcsfq_dynamic_ramp(
    design: Dict[str, float],
    zero_state: Union[Dict[str, Any], pd.Series],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_c: float,
    Omega: float,
    overload_factor: float = 1.05,
    x_to_threshold: float = 1.0,
    eta_i_initial: float = 0.0,
    x_max: float = 200.0,
    max_step: float = 0.05,
    method: str = "Radau",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    velocity_tol: float = 1e-3,
    phase_tol: float = 0.25,
    target_pulses: int = 1,
    n_s: int = 0,
    n_main: int = 0,
    dense_output: bool = False,
    process: Optional[Dict[str, float]] = None,
    Ic_J1_A: Optional[float] = None,
    Jc_A_per_m2: Optional[float] = None,
    Cspec_F_per_m2: Optional[float] = None,
) -> Tuple[Dict[str, Any], Any]:
    """
    Simulate WRspice-like ramp-driven DCSFQ dynamics.

    Initial condition:
        phi(0) = zero-input static state
        phi'(0) = 0

    Input profile:
        eta_i ramps from eta_i_initial to eta_i_c in normalized time
        x_to_threshold. It then continues at the same slope to
        overload_factor*eta_i_c and is held constant.

    The default x_to_threshold=1 corresponds to a physical threshold-ramp time
    of 1/omega_c.

    omega_c is not needed by the dimensionless ODE, but if process information
    is supplied it is included in the result dictionary for physical-time
    interpretation.
    """
    if beta_c <= 0:
        raise ValueError("beta_c must be positive for the second-order ODE.")
    if Omega <= 0:
        raise ValueError("Omega must be positive.")

    eta_i_c = get_eta_i_critical_from_state(first_crit)
    y0 = make_zero_velocity_initial_condition(zero_state)
    phi_initial = y0[:3].copy()

    def eta_i_func(x: float) -> float:
        return eta_i_ramp_hold_profile(
            x=x,
            eta_i_c=eta_i_c,
            overload_factor=overload_factor,
            x_to_threshold=x_to_threshold,
            eta_i_initial=eta_i_initial,
        )

    def rhs(x: float, y: np.ndarray) -> np.ndarray:
        return dcsfq_dynamic_rhs_eta_func(
            x=x,
            y=y,
            design=design,
            beta_c=beta_c,
            Omega=Omega,
            eta_i_func=eta_i_func,
            n_s=n_s,
            n_main=n_main,
        )

    sol = solve_ivp(
        rhs,
        t_span=(0.0, float(x_max)),
        y0=y0,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        dense_output=dense_output,
    )

    result = classify_dynamic_solution_from_initial_phi(
        sol=sol,
        phi_initial=phi_initial,
        velocity_tol=velocity_tol,
        phase_tol=phase_tol,
        target_pulses=target_pulses,
        target_final_phi=None,
    )

    eta_i_final = overload_factor * eta_i_c
    slope = (eta_i_c - eta_i_initial) / x_to_threshold
    x_hold = (eta_i_final - eta_i_initial) / slope if abs(slope) > 1e-30 else 0.0

    result.update({
        "beta_c": float(beta_c),
        "Omega": float(Omega),
        "eta_i_c": float(eta_i_c),
        "eta_i_initial": float(eta_i_initial),
        "eta_i_final": float(eta_i_final),
        "overload_factor": float(overload_factor),
        "x_to_threshold": float(x_to_threshold),
        "x_hold": float(x_hold),
        "x_max": float(x_max),
        "max_step": float(max_step),
        "method": method,
        "target_pulses": int(target_pulses),
        "drive_type": "ramp_hold",
    })

    if process is not None:
        Ic_J1_A = process["Ic_J1_A"]
        Jc_A_per_m2 = process["Jc_A_per_m2"]
        Cspec_F_per_m2 = process["Cspec_F_per_m2"]

    if Ic_J1_A is not None and Jc_A_per_m2 is not None and Cspec_F_per_m2 is not None:
        proc = omega_c_from_process(
            beta_c=beta_c,
            Ic_A=float(Ic_J1_A),
            Jc_A_per_m2=float(Jc_A_per_m2),
            Cspec_F_per_m2=float(Cspec_F_per_m2),
        )
        result.update(proc)
        omega_c = proc["omega_c_rad_per_s"]
        result["t_to_threshold_s"] = float(x_to_threshold) / omega_c
        result["t_hold_s"] = float(x_hold) / omega_c
        result["t_final_s"] = float(x_max) / omega_c
        result["physical_ramp_rate_eta_i_per_s"] = float(slope) * omega_c
    else:
        result["omega_c_rad_per_s"] = np.nan
        result["t_to_threshold_s"] = np.nan
        result["t_hold_s"] = np.nan
        result["t_final_s"] = np.nan
        result["physical_ramp_rate_eta_i_per_s"] = np.nan

    return result, sol


def _simulate_one_beta_omega_ramp_task(args: Tuple[Any, ...]) -> Dict[str, Any]:
    design, zero_state, first_crit, beta_c, Omega, sim_kwargs = args
    try:
        result, _ = simulate_dcsfq_dynamic_ramp(
            design=design,
            zero_state=zero_state,
            first_crit=first_crit,
            beta_c=beta_c,
            Omega=Omega,
            **sim_kwargs,
        )
        result["simulation_failed"] = False
        result["fail_reason"] = None
        return result
    except Exception as e:
        return {
            "beta_c": float(beta_c),
            "Omega": float(Omega),
            "simulation_failed": True,
            "fail_reason": f"{type(e).__name__}: {e}",
            "n_pulses_J1_net": np.nan,
            "n_pulses_J2_net": np.nan,
            "n_pulses_J3_net": np.nan,
            "n_pulses_J1_max": np.nan,
            "n_pulses_J2_max": np.nan,
            "n_pulses_J3_max": np.nan,
            "single_sfq_strict": False,
            "single_sfq_J1_only": False,
            "relaxed": False,
            "near_target": False,
            "running_or_not_relaxed": True,
            "drive_type": "ramp_hold",
        }


def _evaluate_tasks_parallel(
    tasks: List[Tuple[Any, ...]],
    worker: Callable[[Tuple[Any, ...]], Dict[str, Any]],
    n_workers: int = 1,
    show_progress: bool = True,
    desc: str = "Dynamic sweep",
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Shared task evaluator for grid and adaptive ramp sweeps."""
    rows: List[Dict[str, Any]] = []

    if int(n_workers) == 1:
        iterator = tasks
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(tasks), desc=desc)
        for task in iterator:
            rows.append(worker(task))
        return rows

    if parallel_backend not in {"process", "thread"}:
        raise ValueError("parallel_backend must be 'process' or 'thread'.")

    if parallel_backend == "process":
        if mp_start_method is not None:
            ctx = mp.get_context(mp_start_method)
            executor_cm = ProcessPoolExecutor(max_workers=int(n_workers), mp_context=ctx)
        else:
            executor_cm = ProcessPoolExecutor(max_workers=int(n_workers))
    else:
        executor_cm = ThreadPoolExecutor(max_workers=int(n_workers))

    with executor_cm as executor:
        futures = [executor.submit(worker, task) for task in tasks]
        iterator = as_completed(futures)
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc=desc)
        for fut in iterator:
            rows.append(fut.result())

    return rows


def _add_boolean_float_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["single_sfq_strict", "single_sfq_J1_only", "relaxed", "near_target"]:
        if col in df.columns:
            df[col + "_float"] = df[col].astype(float)
    return df


def sweep_beta_omega_dynamic_ramp(
    design: Dict[str, float],
    zero_state: Union[Dict[str, Any], pd.Series],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_values: Sequence[float],
    Omega_values: Sequence[float],
    n_workers: int = 1,
    show_progress: bool = True,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    **sim_kwargs: Any,
) -> pd.DataFrame:
    """
    Grid sweep over beta_c and Omega using the ramp-and-hold input profile.

    This is the recommended dynamic sweep for comparison to WRspice-style
    input-current ramp simulations.
    """
    tasks = [
        (design, zero_state, first_crit, float(beta), float(Omega), sim_kwargs)
        for beta in beta_values
        for Omega in Omega_values
    ]

    rows = _evaluate_tasks_parallel(
        tasks=tasks,
        worker=_simulate_one_beta_omega_ramp_task,
        n_workers=n_workers,
        show_progress=show_progress,
        desc="Dynamic ramp sweep",
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
    )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(["beta_c", "Omega"]).reset_index(drop=True)
        df = _add_boolean_float_columns(df)
    return df


def sweep_beta_omega_dynamic_ramp_adaptive(
    design: Dict[str, float],
    zero_state: Union[Dict[str, Any], pd.Series],
    first_crit: Union[Dict[str, Any], pd.Series],
    beta_values: Sequence[float],
    Omega_values: Sequence[float],
    pass_col: str = "single_sfq_J1_only",
    n_adapt_iterations: int = 4,
    max_new_points_per_iteration: Optional[int] = None,
    n_workers: int = 1,
    show_progress: bool = True,
    parallel_backend: str = "process",
    mp_start_method: Optional[str] = None,
    **sim_kwargs: Any,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Adaptive beta/Omega sweep using the ramp-and-hold input profile.

    Starts from a coarse grid, then refines Delaunay edges where pass_col changes.
    """
    beta_values = np.asarray(beta_values, dtype=float)
    Omega_values = np.asarray(Omega_values, dtype=float)
    beta_bounds = (float(np.min(beta_values)), float(np.max(beta_values)))
    Omega_bounds = (float(np.min(Omega_values)), float(np.max(Omega_values)))

    dyn_df = sweep_beta_omega_dynamic_ramp(
        design=design,
        zero_state=zero_state,
        first_crit=first_crit,
        beta_values=beta_values,
        Omega_values=Omega_values,
        n_workers=n_workers,
        show_progress=show_progress,
        parallel_backend=parallel_backend,
        mp_start_method=mp_start_method,
        **sim_kwargs,
    )

    history = [{
        "iteration": 0,
        "stage": "initial",
        "n_total_evaluated": len(dyn_df),
        "n_pass": int(dyn_df[pass_col].astype(bool).sum()) if pass_col in dyn_df else 0,
        "n_new_points": len(dyn_df),
    }]

    for iteration in range(1, int(n_adapt_iterations) + 1):
        new_points = propose_beta_omega_boundary_refinement_points(
            dyn_df=dyn_df,
            pass_col=pass_col,
            beta_bounds=beta_bounds,
            Omega_bounds=Omega_bounds,
        )

        if max_new_points_per_iteration is not None and len(new_points) > max_new_points_per_iteration:
            new_points = new_points[:int(max_new_points_per_iteration)]

        if len(new_points) == 0:
            history.append({
                "iteration": iteration,
                "stage": "adaptive",
                "n_total_evaluated": len(dyn_df),
                "n_pass": int(dyn_df[pass_col].astype(bool).sum()) if pass_col in dyn_df else 0,
                "n_new_points": 0,
            })
            break

        tasks = [
            (design, zero_state, first_crit, float(beta), float(Omega), sim_kwargs)
            for beta, Omega in new_points
        ]

        rows = _evaluate_tasks_parallel(
            tasks=tasks,
            worker=_simulate_one_beta_omega_ramp_task,
            n_workers=n_workers,
            show_progress=show_progress,
            desc=f"Adaptive dynamic ramp sweep {iteration}",
            parallel_backend=parallel_backend,
            mp_start_method=mp_start_method,
        )

        new_df = pd.DataFrame(rows)
        if len(new_df) > 0:
            new_df = _add_boolean_float_columns(new_df)

        dyn_df = pd.concat([dyn_df, new_df], ignore_index=True)
        dyn_df = dyn_df.drop_duplicates(subset=["beta_c", "Omega"], keep="first").reset_index(drop=True)
        dyn_df = dyn_df.sort_values(["beta_c", "Omega"]).reset_index(drop=True)

        history.append({
            "iteration": iteration,
            "stage": "adaptive",
            "n_total_evaluated": len(dyn_df),
            "n_pass": int(dyn_df[pass_col].astype(bool).sum()) if pass_col in dyn_df else 0,
            "n_new_points": len(new_df),
        })

    return dyn_df, pd.DataFrame(history)


def plot_input_ramp_profile(
    first_crit: Union[Dict[str, Any], pd.Series],
    overload_factor: float = 1.05,
    x_to_threshold: float = 1.0,
    eta_i_initial: float = 0.0,
    x_max: Optional[float] = None,
    ax: Optional[Any] = None,
):
    """Plot eta_i(x) for the ramp-and-hold profile."""
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")
    eta_i_c = get_eta_i_critical_from_state(first_crit)
    if x_max is None:
        x_max = max(2.0, 1.25 * overload_factor * x_to_threshold)
    x = np.linspace(0.0, float(x_max), 500)
    y = eta_i_ramp_hold_profile_array(
        x,
        eta_i_c=eta_i_c,
        overload_factor=overload_factor,
        x_to_threshold=x_to_threshold,
        eta_i_initial=eta_i_initial,
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure
    ax.plot(x, y)
    ax.axhline(eta_i_c, linewidth=0.8, linestyle="--", label=r"$\eta_{i,c}$")
    ax.set_xlabel(r"normalized time $x=\omega_c t$")
    ax.set_ylabel(r"input current $\eta_i(x)$")
    ax.set_title("Ramp-and-hold input profile")
    ax.legend()
    fig.tight_layout()
    return fig, ax


# Refresh __all__ after appending ramp-driven helpers.
__all__ = [name for name in globals() if not name.startswith("_")]

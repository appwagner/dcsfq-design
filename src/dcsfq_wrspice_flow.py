"""
dcsfq_wrspice_flow_v15.py

Bridge from the analytic DC-SFQ design flow to WRSpice/pyWRspice
transient simulations for detailed bias/input operating maps, process-yield
analysis, and dynamic beta_c/Omega sweeps.  Version 15 adds pulse-work integration through the end of hold only, summary work metrics in swept operating maps, dimensional/dimensionless plotting axes, and analytic-threshold overlays for comparing static thresholds to transient operating maps.

Major assumptions implemented in this version
---------------------------------------------
1. All Josephson junctions are fabricated in the same process step and use the
   same WRSpice JJ model.  Relative JJ sizes are represented only by WRSpice
   `ics=` instance critical-current values:

       J1 area = 1
       J2 area = 1 / alpha
       J3 area = j3_area_scale   (default: 1)

2. The input/J2 branch topology is

       n1 -- J2 -- n2 -- LS -- 0

   with J1 from n1 to ground.  Thus LS is the inductive shunt from the J2
   branch to ground, and the input current always has an inductive path to
   ground.  With positive input current injected into node n2, the static
   relation is

       phi_J1 = phi_J2 + ell_s * (eta_i + (1/alpha) sin(phi_J2)).

3. The SPICE flow consumes `margin_df`, not bare `sweep_df`.  `margin_df` is
   expected to include the design variables plus the analytically-estimated
   input threshold and bias-scale/bias-current range used to seed the adaptive
   SPICE margin sweep.

4. Nominal margin and Monte-Carlo yield are both computed by a 1-D adaptive
   sweep.  The initial grid comes from the analytic margin estimate.  Binary
   margin sweeps refine pass/fail edges.  Yield sweeps refine probability gray
   zones.

The JTL output stage is biased by default at phi_JTL=pi/4.  Since the
analytic zero-input DCSFQ design convention sets phi_J3=pi/4, the coupling
inductor between DCSFQ and JTL has zero nominal DC current before a pulse
arrives.

The module follows the pyWRspice pattern used in the Asynchronous TFF notebook:
render a parameterized netlist, run simulation.WRWrapper, convert raw data to a
DataFrame, and classify circuit behavior from saved waveforms in Python.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
import concurrent.futures as cf
import math
import os
import tempfile

import numpy as np
import pandas as pd
try:
    from scipy.spatial import Delaunay, QhullError
except Exception:  # pragma: no cover - scipy is expected but keep importable
    Delaunay = None
    class QhullError(Exception):
        pass

PHI0 = 2.067833848e-15  # Wb
TWOPI = 2.0 * math.pi


def _iter_progress(iterable: Iterable[Any], *, total: Optional[int] = None, desc: Optional[str] = None, enabled: bool = True) -> Iterable[Any]:
    """Wrap an iterable in tqdm.auto.tqdm when requested and available."""
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc)
    except Exception:
        return iterable


# -----------------------------------------------------------------------------
# MIT LL SFQ5ee resistor-process metadata
# -----------------------------------------------------------------------------


MITLL_RESISTOR_PROCESSES: dict[str, dict[str, float]] = {
    # The guide describes the offered resistor processes as nominally 2 and
    # 6 ohm/square.  The measured sheet-resistance means/sigmas are retained
    # for Monte-Carlo variation estimates.
    "standard": {
        "nominal_sheet_resistance_ohm": 2.0,
        "measured_sheet_resistance_ohm": 1.92,
        "measured_sheet_sigma_ohm": 0.05,
        "sheet_inductance_h": 1.132e-12,
        "nearest_1um_cv": 0.003,
        "nearest_350nm_cv": 0.005,
        "die_cv": 0.007,
        "cross_wafer_cv": 0.02,
        "wafer_cv": 0.03,
        "interface_current_limit_a_per_um": 2.0e-3,
    },
    "high": {
        "nominal_sheet_resistance_ohm": 6.0,
        "measured_sheet_resistance_ohm": 6.05,
        "measured_sheet_sigma_ohm": 0.42,
        # The guide uses the 2-ohm process value as the starting estimate for
        # the high-resistance option.
        "sheet_inductance_h": 1.132e-12,
        # Device-level resistor-locality data were reported for the standard
        # resistor structures; use the same locality CVs as a practical default
        # and prefer ``sheet`` scope when modeling high-resistor wafer spreads.
        "nearest_1um_cv": 0.003,
        "nearest_350nm_cv": 0.005,
        "die_cv": 0.007,
        "cross_wafer_cv": 0.02,
        "wafer_cv": 0.03,
        "interface_current_limit_a_per_um": 0.6e-3,
    },
}


def _canonical_resistor_process(name: Optional[str]) -> str:
    key = (name or "standard").strip().lower().replace("-", "_")
    aliases = {
        "std": "standard",
        "standard_2ohm": "standard",
        "2ohm": "standard",
        "2_ohm": "standard",
        "high_6ohm": "high",
        "6ohm": "high",
        "6_ohm": "high",
    }
    key = aliases.get(key, key)
    if key not in MITLL_RESISTOR_PROCESSES:
        raise ValueError(f"Unknown resistor process {name!r}; expected one of {sorted(MITLL_RESISTOR_PROCESSES)}")
    return key


def _canonical_resistor_role(role: str) -> str:
    key = str(role).strip().lower().replace("-", "_")
    aliases = {
        "rsh": "shunt",
        "external_shunt": "shunt",
        "bias": "bias",
        "rbias": "bias",
        "main_bias": "bias",
        "input": "input",
        "rin": "input",
        "jtl": "jtl_bias",
        "jtl_bias": "jtl_bias",
        "rjtl": "jtl_bias",
    }
    return aliases.get(key, key)


# -----------------------------------------------------------------------------
# Small data-access helpers
# -----------------------------------------------------------------------------


def _as_float(x: Any, default: Optional[float] = None) -> float:
    if x is None:
        if default is None:
            raise ValueError("Missing required numeric value")
        return float(default)
    try:
        if pd.isna(x):
            if default is None:
                raise ValueError("Missing required numeric value")
            return float(default)
    except TypeError:
        pass
    return float(x)


def _is_present(x: Any) -> bool:
    if x is None:
        return False
    try:
        return not bool(pd.isna(x))
    except TypeError:
        return True


def _first_present(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    """Return the first present, non-null value from row for a list of aliases."""
    for name in names:
        if name in row and _is_present(row[name]):
            return row[name]
    return default


def _fmt_spice(x: float) -> str:
    """Compact scientific notation accepted by WRSpice."""
    return f"{float(x):.12e}"


def _format_area_expr(x: float) -> str:
    """Format a WRSpice area multiplier without engineering suffix ambiguity."""
    return f"{float(x):.12g}"


# -----------------------------------------------------------------------------
# Physical conversions
# -----------------------------------------------------------------------------


def junction_area_from_diameter_um(diameter_um: float) -> float:
    """Circular junction area in um^2 from diameter in um."""
    return 0.25 * math.pi * float(diameter_um) ** 2


def diameter_from_junction_area_um2(area_um2: float) -> float:
    """Circular junction diameter in um from area in um^2."""
    return math.sqrt(4.0 * float(area_um2) / math.pi)


def dimless_ell_to_henry(ell: float, ic_ref_a: float) -> float:
    """Convert ell = 2*pi*L*Ic_ref/Phi0 to inductance in H."""
    return float(ell) * PHI0 / (TWOPI * float(ic_ref_a))


def henry_to_dimless_ell(inductance_h: float, ic_ref_a: float) -> float:
    """Convert inductance in H to ell = 2*pi*L*Ic_ref/Phi0."""
    return TWOPI * float(inductance_h) * float(ic_ref_a) / PHI0


def jtl_bias_eta_from_phase(phase_rad: float = math.pi / 4.0) -> float:
    """Return normalized JTL bias current eta=sin(phi) for a target static phase."""
    eta = math.sin(float(phase_rad))
    if not (0.0 < eta < 1.0):
        raise ValueError("phase_rad must produce 0 < sin(phase_rad) < 1 for a static JTL bias")
    return eta


def normalized_lcpl_current_from_phase_mismatch(
    *,
    phi_dcsfq_out_rad: float = math.pi / 4.0,
    phi_jtl_rad: float = math.pi / 4.0,
    ell_couple: float,
) -> float:
    """Estimate normalized current through the DCSFQ-to-JTL coupling inductor.

    The dimensionless inductor relation is eta_L = (phi_left - phi_right)/ell.
    For the intended nominal operating point phi_DCSFQ,J3=phi_JTL=pi/4, this
    returns zero.  The result is normalized to the J1/J3 critical current.
    """
    if float(ell_couple) <= 0:
        raise ValueError("ell_couple must be positive")
    return (float(phi_dcsfq_out_rad) - float(phi_jtl_rad)) / float(ell_couple)


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessModel:
    """MIT-LL/SFQ5ee-oriented JJ/process model for WRSpice decks.

    Defaults correspond to the MIT LL SFQ5ee 100 uA/um^2 process values used
    in the 2022 model guide: Jc=100 uA/um^2, Cs=70 fF/um^2, IcRn=1.6 mV,
    Vg=2.6 mV, and Rsg/Rn≈8.  The Josephson barrier model is shared by all
    junctions.  Different damping is implemented by explicit external shunt
    branches, not by changing the fabrication model.

    omega controls the J2 damping branch in the normalized dynamic equation

        alpha*eta_J2 = sin(phi2) + (alpha*Omega/omega_c)*phidot2 + ...

    using R_T,J2 = R_T,J1 / Omega.  Thus Omega < 1 makes J2 less damped
    relative to the same-size J1/J3 shunts; Omega=1 uses the same total shunt
    resistance as J1/J3.
    """

    jc_a_per_um2: float = 100e-6         # MIT LL SFQ5ee target Jc
    cj_f_per_um2: float = 70e-15         # Cs, fF/um^2 -> F/um^2
    beta_c: float = 1.0                  # target J1/J3 Stewart-McCumber beta_c
    omega: float = 1.0                   # J2 damping multiplier in alpha*Omega/omega_c
    icrn_v: float = 1.6e-3               # IcRn product
    rsg_over_rn: float = 8.0             # subgap-to-normal resistance ratio
    gap_voltage_v: float = 2.6e-3        # Nb gap voltage used in MIT LL guide
    shunt_sheet_resistance_ohm: float = 2.0
    shunt_sheet_inductance_h: float = 1.132e-12
    # Resistor process choice for the wafer.  MITLL SFQ5ee offers standard
    # and high R5 options, but only one value is available on a given wafer;
    # therefore the same process applies to shunts, bias resistors, input
    # resistors, and JTL-bias resistors within one rendered circuit.
    resistor_process: str = "standard"
    include_external_shunts: bool = True
    include_shunt_inductance: bool = True
    min_external_shunt_ohm: float = 1.0e-6
    open_shunt_ohm: float = 1.0e12
    level: int = 1

    # Legacy/advanced WRSpice fields retained for compatibility with v1-v3.
    # They are ignored by the MITLL RLCSJ renderer unless include_external_shunts=False.
    rsub_ohm: Optional[float] = None
    lsh0_h: Optional[float] = None
    lsh1_h: Optional[float] = None

    @classmethod
    def mitll_sfq5ee(
        cls,
        *,
        beta_c: float = 1.0,
        omega: float = 1.0,
        resistor_process: str = "standard",
        # Deprecated v8 role-specific arguments are accepted only as aliases
        # for backward compatibility.  They must all match resistor_process
        # because a single wafer has one R5 resistor process.
        shunt_resistor_process: Optional[str] = None,
        bias_resistor_process: Optional[str] = None,
        input_resistor_process: Optional[str] = None,
        jtl_bias_resistor_process: Optional[str] = None,
        **kwargs: Any,
    ) -> "ProcessModel":
        """Convenience constructor for the MIT LL SFQ5ee defaults.

        ``resistor_process`` selects the one R5 process used by every explicit
        resistor in the circuit.  Role-specific resistor-process overrides from
        v8 are no longer physically allowed; if supplied, they must equal
        ``resistor_process`` and are ignored.
        """
        base = _canonical_resistor_process(resistor_process)
        legacy = {
            "shunt_resistor_process": shunt_resistor_process,
            "bias_resistor_process": bias_resistor_process,
            "input_resistor_process": input_resistor_process,
            "jtl_bias_resistor_process": jtl_bias_resistor_process,
        }
        for name, value in legacy.items():
            if value is not None and _canonical_resistor_process(value) != base:
                raise ValueError(
                    f"{name}={value!r} conflicts with resistor_process={base!r}. "
                    "Only one resistor process is available on a given wafer, "
                    "so all shunt, bias, input, and JTL-bias resistors must use the same process."
                )
        cfg = MITLL_RESISTOR_PROCESSES[base]
        kwargs.setdefault("shunt_sheet_resistance_ohm", cfg["nominal_sheet_resistance_ohm"])
        kwargs.setdefault("shunt_sheet_inductance_h", cfg["sheet_inductance_h"])
        return cls(
            beta_c=beta_c,
            omega=omega,
            resistor_process=base,
            **kwargs,
        )

    def resistor_process_name_for_role(self, role: str = "any") -> str:
        """Return the wafer-level resistor process.

        The role argument is accepted for compatibility with v8 call sites,
        but shunt, bias, input, and JTL-bias resistors all use the same R5
        process in one implementation.
        """
        _canonical_resistor_role(role)  # validates/normalizes common aliases; return is intentionally unused.
        return _canonical_resistor_process(self.resistor_process)

    def resistor_process_params(self, role: str = "any") -> dict[str, float]:
        return dict(MITLL_RESISTOR_PROCESSES[self.resistor_process_name_for_role(role)])

    def resistor_cv_for_role(self, role: str = "any", scope: str = "die") -> float:
        """Return a fractional 1-sigma resistor variation for the wafer process.

        Supported scopes are ``none``, ``nearest_1um``, ``nearest_350nm``,
        ``die``, ``cross_wafer``, ``wafer``, and ``sheet``.  ``sheet`` uses the
        measured sheet-resistance sigma/mean for the selected resistor process.
        The role argument is retained only for v8 compatibility.
        """
        scope_key = str(scope or "none").strip().lower().replace("-", "_")
        if scope_key in {"none", "off", "0"}:
            return 0.0
        cfg = self.resistor_process_params(role)
        if scope_key in {"sheet", "sheet_resistance", "measured_sheet"}:
            return float(cfg["measured_sheet_sigma_ohm"]) / float(cfg["measured_sheet_resistance_ohm"])
        lookup = {
            "nearest": "nearest_1um_cv",
            "nearest_neighbor": "nearest_1um_cv",
            "nearest_1um": "nearest_1um_cv",
            "nearest_350nm": "nearest_350nm_cv",
            "die": "die_cv",
            "chip": "die_cv",
            "cross_wafer": "cross_wafer_cv",
            "wafer": "wafer_cv",
            "wafer_to_wafer": "wafer_cv",
        }
        if scope_key not in lookup:
            raise ValueError(f"Unknown resistor variation scope {scope!r}")
        return float(cfg[lookup[scope_key]])

    def nominal_ic(self, area_um2: float) -> float:
        return self.jc_a_per_um2 * float(area_um2)

    def nominal_cap(self, area_um2: float) -> float:
        return self.cj_f_per_um2 * float(area_um2)

    @property
    def unit_area_rn_ohm(self) -> float:
        return self.icrn_v / self.jc_a_per_um2

    @property
    def unit_area_rsg_ohm(self) -> float:
        return self.rsg_over_rn * self.unit_area_rn_ohm

    @property
    def unit_area_cap_f(self) -> float:
        return self.cj_f_per_um2

    def rn_for_area(self, area_um2: float) -> float:
        return self.icrn_v / self.nominal_ic(area_um2)

    def rsg_for_area(self, area_um2: float) -> float:
        return self.rsg_over_rn * self.rn_for_area(area_um2)

    def total_shunt_resistance_for(self, icrit_a: float, cap_f: float, *, beta_c: Optional[float] = None) -> float:
        """Effective total subgap shunt resistance needed for beta_c."""
        beta = self.beta_c if beta_c is None else float(beta_c)
        if icrit_a <= 0 or cap_f <= 0:
            raise ValueError("icrit_a and cap_f must be positive")
        return math.sqrt(beta * PHI0 / (TWOPI * icrit_a * cap_f))

    def external_shunt_resistance_for_area(
        self,
        area_scale: float,
        *,
        j1_area_um2: float,
        damping_multiplier: float = 1.0,
        beta_c_override: Optional[float] = None,
    ) -> float:
        """External Rsh giving the requested effective damping for an instance.

        damping_multiplier scales the damping coefficient relative to J1/J3.
        For J2, pass process.omega.  Internally this sets RT_target = RT_J1 /
        damping_multiplier.  The external resistor is then chosen so that
        Rsh || Rsg(instance) = RT_target.

        beta_c_override is used for the JTL receiver junctions.  The DCSFQ
        device junctions may be swept over beta_c, while the JTL stages should
        remain conventional beta_c=1 receivers.
        """
        if damping_multiplier <= 0:
            raise ValueError("damping_multiplier must be positive")
        ic1 = self.nominal_ic(j1_area_um2)
        cap1 = self.nominal_cap(j1_area_um2)
        rt_j1 = self.total_shunt_resistance_for(ic1, cap1, beta_c=beta_c_override)
        rt_target = rt_j1 / float(damping_multiplier)
        area_um2 = float(j1_area_um2) * float(area_scale)
        rsg = self.rsg_for_area(area_um2)
        if rt_target >= rsg:
            # The internal subgap resistance already damps more strongly than the
            # requested open-shunt target.  Use an effectively open external shunt.
            return self.open_shunt_ohm
        return max(self.min_external_shunt_ohm, rt_target * rsg / (rsg - rt_target))

    def shunt_inductance_for_resistance(self, rsh_ohm: float) -> float:
        if (not self.include_shunt_inductance) or rsh_ohm >= 0.1 * self.open_shunt_ohm:
            return 0.0
        return (float(rsh_ohm) / float(self.shunt_sheet_resistance_ohm)) * float(self.shunt_sheet_inductance_h)

    def vshunt_for(self, icrit_a: float, cap_f: float) -> float:
        """Legacy WRSpice vshunt value for the old compact shunt model."""
        return icrit_a * self.total_shunt_resistance_for(icrit_a, cap_f)


@dataclass(frozen=True)
class DCSFQDesign:
    """Nominal physical implementation of one row from margin_df."""

    design_id: Any
    alpha: float
    ell_s: float
    ell_1: float
    ell_2: float
    eta_b: float
    eta_i_threshold: float
    j1_area_um2: float
    j3_area_scale: float = 1.0
    analytic_bias_scale_min: Optional[float] = None
    analytic_bias_scale_max: Optional[float] = None
    analytic_bias_scale_center: Optional[float] = None
    source_row_index: Optional[int] = None

    @property
    def j1_area_scale(self) -> float:
        return 1.0

    @property
    def j2_area_scale(self) -> float:
        return 1.0 / self.alpha

    @property
    def j3_area_um2(self) -> float:
        return self.j1_area_um2 * self.j3_area_scale

    @property
    def j2_area_um2(self) -> float:
        return self.j1_area_um2 / self.alpha

    def ic_ref_a(self, process: ProcessModel) -> float:
        return process.nominal_ic(self.j1_area_um2)

    def cap_ref_f(self, process: ProcessModel) -> float:
        return process.nominal_cap(self.j1_area_um2)

    def l_values_h(self, process: ProcessModel) -> dict[str, float]:
        ic = self.ic_ref_a(process)
        return {
            "ls_h": dimless_ell_to_henry(self.ell_s, ic),
            "l1_h": dimless_ell_to_henry(self.ell_1, ic),
            "l2_h": dimless_ell_to_henry(self.ell_2, ic),
        }

    def input_threshold_a(self, process: ProcessModel) -> float:
        return self.eta_i_threshold * self.ic_ref_a(process)

    def nominal_bias_a(self, process: ProcessModel) -> float:
        return self.eta_b * self.ic_ref_a(process)

    @property
    def j1_diameter_um(self) -> float:
        return diameter_from_junction_area_um2(self.j1_area_um2)


@dataclass(frozen=True)
class CircuitTiming:
    """Transient stimulus, voltage-drive, and output-stage settings."""

    tstep_s: float = 0.25e-12
    tstop_s: float = 220e-12
    bias_ramp_s: float = 20e-12
    input_delay_s: float = 60e-12
    input_rise_s: float = 2e-12
    input_fall_s: float = 2e-12
    input_width_s: float = 60e-12
    input_period_s: float = 120e-12
    maxdata: int = 8192000

    # Voltage-source/resistor drive.  The bias resistor is sized so that at
    # bias_voltage_v it sources the nominal analytic design bias current.
    bias_voltage_v: float = 2.6e-3
    input_resistance_ohm: float = 50.0

    # JTL output stage.  The DCSFQ-to-JTL coupling inductance is ell_total/2;
    # the JTL inter-junction inductance is ell_total.  JTL junctions use the same instance critical current as J1/J3.
    #
    # By default, the JTL bias is specified by a target static phase pi/4.
    # Since I_JTL/Ic = sin(phi_JTL), this corresponds to eta=sin(pi/4).
    # When the DCSFQ zero-input output junction also satisfies phi_J3=pi/4,
    # the phase drop across LCPL is zero and the JTL does not pre-load the
    # DCSFQ at nominal bias.  Set jtl_bias_eta explicitly to override the
    # phase-derived current.
    include_jtl_stage: bool = True
    jtl_bias_phase_rad: float = math.pi / 4.0
    jtl_bias_eta: Optional[float] = None
    jtl_bias_scale_with_main_bias: bool = False
    output_load_resistance_ohm: float = 1.0e6
    l_output_h: float = 1.0e-12

    # Switching-event analysis windows.
    edge_window_pre_s: float = 5e-12
    edge_window_post_s: float = 35e-12
    event_count_tolerance: float = 0.35

    def resolved_jtl_bias_eta(self) -> float:
        """Return normalized JTL bias current Ic^-1 I_bias.

        If jtl_bias_eta is supplied, it is used directly for backward
        compatibility.  Otherwise, the current is derived from the target
        static phase through eta=sin(phi).
        """
        if self.jtl_bias_eta is not None:
            eta = float(self.jtl_bias_eta)
        else:
            eta = math.sin(float(self.jtl_bias_phase_rad))
        if not (0.0 < eta < 1.0):
            raise ValueError("JTL bias eta must be between 0 and 1 for a zero-voltage static state")
        return eta

    def resolved_jtl_bias_phase_rad(self) -> float:
        """Return the static JTL phase implied by the configured bias."""
        if self.jtl_bias_eta is not None:
            eta = min(1.0, max(-1.0, float(self.jtl_bias_eta)))
            return math.asin(eta)
        return float(self.jtl_bias_phase_rad)




@dataclass(frozen=True)
class VariationModel:
    """Monte-Carlo process variation model.

    ``sigma_jc`` is fractional 1-sigma variation of critical-current density.
    It scales the single common JJ process, so all JJs remain on the same
    process step and retain fixed relative sizes through ``ics=`` instance
    critical-current values.

    ``sigma_l`` is fractional 1-sigma common-mode superconducting-inductance
    variation.  Optional ``sigma_l_local`` adds independent inductor-level
    variation for L1/L2/LS.

    Resistor variation is enabled by ``include_resistor_variation``.  If
    ``sigma_resistor_global`` is ``None``, the selected MITLL wafer-level
    resistor process and ``resistor_variation_scope`` determine the global
    fractional sigma used by every explicit resistor.  ``sigma_resistor_local``
    can be used to add independent resistor-to-resistor variation.
    Shunt-inductance variation uses the same scale as the corresponding shunt
    resistor because that inductance is attributed to the resistor branch.
    """

    sigma_jc: float = 0.0
    sigma_jc_local: float = 0.0
    sigma_l: float = 0.0
    sigma_l_local: float = 0.0
    cap_tracks_jc: bool = False
    keep_beta_c: bool = True
    clip_min_scale: float = 0.05
    include_resistor_variation: bool = False
    resistor_variation_scope: str = "die"
    sigma_resistor_global: Optional[float] = None
    sigma_resistor_local: float = 0.0
    resistor_clip_min_scale: Optional[float] = None

    @classmethod
    def mitll_sfq5ee(
        cls,
        *,
        resistor_variation_scope: str = "wafer",
        sigma_resistor_local: float = 0.007,
        **kwargs: Any,
    ) -> "VariationModel":
        """Convenience constructor enabling Table-6 MITLL SFQ5ee variation.

        Defaults use J5 critical-current Cv values from Table 6 for minimum
        devices: global 0.05 and local 0.02.  Larger junctions may have reduced
        local mismatch; pass an explicit ``sigma_jc_local`` to override.  R5
        local variation defaults to 0.007, and the wafer/global resistor term is
        selected later from the ProcessModel resistor process.
        """
        kwargs.setdefault("sigma_jc", 0.05)
        kwargs.setdefault("sigma_jc_local", 0.02)
        kwargs.setdefault("sigma_l_local", 0.03)
        return cls(
            include_resistor_variation=True,
            resistor_variation_scope=resistor_variation_scope,
            sigma_resistor_local=sigma_resistor_local,
            **kwargs,
        )


@dataclass(frozen=True)
class ProcessSample:
    jc_scale: float = 1.0
    j1_jc_local: float = 1.0
    j2_jc_local: float = 1.0
    j3_jc_local: float = 1.0
    jtl1_jc_local: float = 1.0
    jtl2_jc_local: float = 1.0
    l_scale: float = 1.0
    ls_local: float = 1.0
    l1_local: float = 1.0
    l2_local: float = 1.0
    resistor_global_z: float = 0.0
    rbias_local_z: float = 0.0
    rin_local_z: float = 0.0
    rjtlb1_local_z: float = 0.0
    rjtlb2_local_z: float = 0.0
    rsh1_local_z: float = 0.0
    rsh2_local_z: float = 0.0
    rsh3_local_z: float = 0.0
    rsh4_local_z: float = 0.0
    rsh5_local_z: float = 0.0


@dataclass(frozen=True)
class AdaptiveSweepConfig:
    """Controls the 1-D adaptive sweep in bias scale."""

    coarse_points: int = 9
    max_iters: int = 5
    max_points: int = 65
    min_dx: float = 2.0e-3
    binary_pass_threshold: float = 0.5
    probability_gray_zone: tuple[float, float] = (0.05, 0.95)
    min_probability_jump: float = 0.10
    target_yield: float = 0.95
    include_endpoints: bool = True


@dataclass(frozen=True)
class InputTestSpec:
    """Below/above-threshold input-current amplitudes used at one bias point.

    In v4 this object is normally produced by an input-spec function evaluated
    at the current bias scale, rather than being fixed for the whole sweep.
    The *_eta fields are normalized to the J1/unit-junction critical current
    used for the particular process sample.  They are optional so legacy code
    that only uses physical amperes remains valid.
    """

    low_iin_a: float
    high_iin_a: float
    threshold_a: float
    low_eta: Optional[float] = None
    high_eta: Optional[float] = None
    threshold_eta: Optional[float] = None
    bias_scale: Optional[float] = None
    eta_b_applied: Optional[float] = None
    source: str = "static"


@dataclass(frozen=True)
class CriticalInputSolution:
    """Analytic critical-input solution at phi_J1 = pi/2."""

    eta_i_critical: float
    eta_b_applied: float
    phi1: float
    phi2: float
    phi3: float
    sin_phi2: float
    sin_phi3: float
    alpha: float
    ell_s: float
    ell_1: float
    ell_2: float
    residual_phi3: float


# An input_spec can be either a fixed InputTestSpec or a callable that returns
# a new InputTestSpec for each bias point/process sample.
InputSpecLike = Any


# -----------------------------------------------------------------------------
# Process samples
# -----------------------------------------------------------------------------


def draw_process_samples(
    n: int,
    variation: VariationModel,
    rng: np.random.Generator | int | None = None,
) -> list[ProcessSample]:
    """Draw Monte-Carlo process samples."""
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    def draw(sigma: float, size: int | tuple[int, ...]) -> np.ndarray:
        if sigma == 0:
            return np.ones(size)
        vals = rng.normal(1.0, sigma, size=size)
        return np.clip(vals, variation.clip_min_scale, None)

    jc = draw(variation.sigma_jc, n)
    jj_local = draw(variation.sigma_jc_local, (n, 5))
    lg = draw(variation.sigma_l, n)
    ll = draw(variation.sigma_l_local, (n, 3))
    if variation.include_resistor_variation:
        rz = rng.normal(0.0, 1.0, size=n)
        rl = rng.normal(0.0, 1.0, size=(n, 9))
    else:
        rz = np.zeros(n)
        rl = np.zeros((n, 9))
    return [
        ProcessSample(
            jc_scale=float(jc[i]),
            j1_jc_local=float(jj_local[i, 0]),
            j2_jc_local=float(jj_local[i, 1]),
            j3_jc_local=float(jj_local[i, 2]),
            jtl1_jc_local=float(jj_local[i, 3]),
            jtl2_jc_local=float(jj_local[i, 4]),
            l_scale=float(lg[i]),
            ls_local=float(ll[i, 0]),
            l1_local=float(ll[i, 1]),
            l2_local=float(ll[i, 2]),
            resistor_global_z=float(rz[i]),
            rbias_local_z=float(rl[i, 0]),
            rin_local_z=float(rl[i, 1]),
            rjtlb1_local_z=float(rl[i, 2]),
            rjtlb2_local_z=float(rl[i, 3]),
            rsh1_local_z=float(rl[i, 4]),
            rsh2_local_z=float(rl[i, 5]),
            rsh3_local_z=float(rl[i, 6]),
            rsh4_local_z=float(rl[i, 7]),
            rsh5_local_z=float(rl[i, 8]),
        )
        for i in range(n)
    ]


# -----------------------------------------------------------------------------
# margin_df parsing
# -----------------------------------------------------------------------------


_ALPHA = ["alpha", "α"]
_ELL_S = ["ell_s", "ls", "l_s", "ℓ_s"]
_ELL_SYM = ["ell", "l", "ℓ"]
_ELL_1 = ["ell_1", "ell1", "l1", "ℓ_1"]
_ELL_2 = ["ell_2", "ell2", "l2", "ℓ_2"]
_ETA_B = ["eta_b", "bias_eta", "ib_eta", "η_b", "eta_b_nominal", "nominal_eta_b"]
_ETA_I_THRESHOLD = [
    "eta_i_threshold",
    "input_threshold_eta",
    "eta_i_thresh",
    "eta_i_th",
    "threshold_eta",
    "eta_i_switch",
    "eta_i_boundary",
    "η_i_threshold",
    "η_i",
]

_BIAS_SCALE_LOW = [
    "bias_scale_min",
    "bias_scale_low",
    "bias_low_scale",
    "analytic_bias_scale_min",
    "analytic_bias_scale_low",
    "analytic_margin_low",
    "margin_low",
    "scale_low",
    "ib_scale_low",
    "ibias_scale_low",
]
_BIAS_SCALE_HIGH = [
    "bias_scale_max",
    "bias_scale_high",
    "bias_high_scale",
    "analytic_bias_scale_max",
    "analytic_bias_scale_high",
    "analytic_margin_high",
    "margin_high",
    "scale_high",
    "ib_scale_high",
    "ibias_scale_high",
]
_BIAS_SCALE_CENTER = [
    "bias_scale_center",
    "bias_scale_mid",
    "bias_scale_opt",
    "optimal_bias_scale",
    "analytic_bias_scale_center",
    "analytic_bias_scale_opt",
    "scale_center",
]
_BIAS_ABS_LOW = [
    "eta_b_min",
    "eta_b_low",
    "eta_b_lower",
    "bias_eta_min",
    "bias_eta_low",
    "bias_lower_eta",
    "analytic_eta_b_min",
    "analytic_eta_b_low",
    "ib_eta_min",
    "ib_eta_low",
]
_BIAS_ABS_HIGH = [
    "eta_b_max",
    "eta_b_high",
    "eta_b_upper",
    "bias_eta_max",
    "bias_eta_high",
    "bias_upper_eta",
    "analytic_eta_b_max",
    "analytic_eta_b_high",
    "ib_eta_max",
    "ib_eta_high",
]
_BIAS_ABS_CENTER = [
    "eta_b_center",
    "eta_b_mid",
    "eta_b_opt",
    "bias_eta_center",
    "bias_eta_opt",
    "analytic_eta_b_center",
    "analytic_eta_b_opt",
]

_INPUT_LOW_ETA = [
    "eta_i_low",
    "input_eta_low",
    "input_low_eta",
    "eta_i_below",
    "eta_i_no_pulse",
    "analytic_input_eta_low",
]
_INPUT_HIGH_ETA = [
    "eta_i_high",
    "input_eta_high",
    "input_high_eta",
    "eta_i_above",
    "eta_i_pulse",
    "analytic_input_eta_high",
]
_INPUT_LOW_A = ["input_low_a", "iin_low_a", "i_in_low_a", "input_no_pulse_a"]
_INPUT_HIGH_A = ["input_high_a", "iin_high_a", "i_in_high_a", "input_pulse_a"]


def _extract_j1_area_um2(
    row: Mapping[str, Any],
    *,
    j1_area_um2: Optional[float],
    j1_diameter_um: Optional[float],
) -> float:
    if j1_area_um2 is not None:
        return float(j1_area_um2)
    if j1_diameter_um is not None:
        return junction_area_from_diameter_um(j1_diameter_um)

    row_area = _first_present(row, ["j1_area_um2", "area_um2", "input_junction_area_um2"], None)
    row_diam = _first_present(row, ["j1_diameter_um", "diameter_um", "input_junction_diameter_um"], None)
    if row_area is not None:
        return _as_float(row_area)
    if row_diam is not None:
        return junction_area_from_diameter_um(_as_float(row_diam))
    raise ValueError("Provide j1_area_um2 or j1_diameter_um, or include it in margin_df.")


def _extract_bias_scales(
    row: Mapping[str, Any],
    eta_b: float,
    *,
    allow_fallback: bool,
    fallback_span: tuple[float, float],
) -> tuple[float, float, float]:
    """Extract analytic bias-scale low/high/center from margin_df row.

    If the row carries absolute normalized bias eta_b limits, convert them to
    scale factors relative to the nominal eta_b.
    """
    scale_low = _first_present(row, _BIAS_SCALE_LOW, None)
    scale_high = _first_present(row, _BIAS_SCALE_HIGH, None)
    scale_center = _first_present(row, _BIAS_SCALE_CENTER, None)

    if scale_low is not None and scale_high is not None:
        low = _as_float(scale_low)
        high = _as_float(scale_high)
        center = _as_float(scale_center, 0.5 * (low + high))
        return min(low, high), max(low, high), center

    abs_low = _first_present(row, _BIAS_ABS_LOW, None)
    abs_high = _first_present(row, _BIAS_ABS_HIGH, None)
    abs_center = _first_present(row, _BIAS_ABS_CENTER, None)
    if abs_low is not None and abs_high is not None:
        if eta_b == 0:
            raise ValueError("Cannot convert absolute eta_b limits to scales because eta_b is zero.")
        low = _as_float(abs_low) / eta_b
        high = _as_float(abs_high) / eta_b
        center = _as_float(abs_center, 0.5 * (_as_float(abs_low) + _as_float(abs_high))) / eta_b
        return min(low, high), max(low, high), center

    if allow_fallback:
        low, high = fallback_span
        return min(low, high), max(low, high), 0.5 * (low + high)

    raise ValueError(
        "margin_df row does not contain an analytic bias scale/range. "
        "Add columns such as bias_scale_low/bias_scale_high or eta_b_low/eta_b_high, "
        "or call with allow_fallback_bias_range=True."
    )


def design_from_margin_row(
    row: Mapping[str, Any],
    *,
    j1_area_um2: Optional[float] = None,
    j1_diameter_um: Optional[float] = None,
    j3_area_scale: Optional[float] = None,
    allow_fallback_bias_range: bool = False,
    fallback_bias_scale_span: tuple[float, float] = (0.7, 1.3),
    source_row_index: Optional[int] = None,
) -> DCSFQDesign:
    """Convert one margin_df row into a physical DC-SFQ design.

    Required design columns: alpha, ell_s, ell_1/ell_2 or ell, eta_b,
    eta_i_threshold, and analytic bias range columns.
    """
    alpha = _as_float(_first_present(row, _ALPHA))
    ell_s = _as_float(_first_present(row, _ELL_S))
    ell_sym = _first_present(row, _ELL_SYM, None)
    ell_1 = _as_float(_first_present(row, _ELL_1, ell_sym))
    ell_2 = _as_float(_first_present(row, _ELL_2, ell_sym))
    eta_b = _as_float(_first_present(row, _ETA_B))
    eta_i_threshold = _as_float(_first_present(row, _ETA_I_THRESHOLD))

    area = _extract_j1_area_um2(row, j1_area_um2=j1_area_um2, j1_diameter_um=j1_diameter_um)
    row_j3_scale = _first_present(row, ["j3_area_scale", "j3_scale", "area_j3_scale"], None)
    if j3_area_scale is None:
        j3_area_scale = _as_float(row_j3_scale, 1.0)

    bs_low, bs_high, bs_center = _extract_bias_scales(
        row,
        eta_b,
        allow_fallback=allow_fallback_bias_range,
        fallback_span=fallback_bias_scale_span,
    )

    design_id = _first_present(row, ["design_id", "id", "index"], source_row_index)
    return DCSFQDesign(
        design_id=design_id,
        alpha=alpha,
        ell_s=ell_s,
        ell_1=ell_1,
        ell_2=ell_2,
        eta_b=eta_b,
        eta_i_threshold=eta_i_threshold,
        j1_area_um2=area,
        j3_area_scale=float(j3_area_scale),
        analytic_bias_scale_min=bs_low,
        analytic_bias_scale_max=bs_high,
        analytic_bias_scale_center=bs_center,
        source_row_index=source_row_index,
    )


def margin_df_to_designs(
    margin_df: pd.DataFrame,
    *,
    j1_area_um2: Optional[float] = None,
    j1_diameter_um: Optional[float] = None,
    j3_area_scale: Optional[float] = None,
    only_passing: bool = True,
    pass_column: Optional[str] = None,
    allow_fallback_bias_range: bool = False,
    fallback_bias_scale_span: tuple[float, float] = (0.7, 1.3),
) -> list[DCSFQDesign]:
    """Convert selected rows from margin_df into DCSFQDesign records."""
    df = margin_df.copy()
    if only_passing:
        if pass_column is None:
            for col in [
                "pass",
                "passing",
                "valid",
                "is_valid",
                "analytic_pass",
                "success",
                "has_margin",
            ]:
                if col in df.columns:
                    pass_column = col
                    break
        if pass_column is not None:
            df = df[df[pass_column].astype(bool)]

    designs: list[DCSFQDesign] = []
    for pos, (idx, row) in enumerate(df.iterrows()):
        source_idx = int(pos)
        row_dict = row.to_dict()
        if "design_id" not in row_dict and "id" not in row_dict and "index" not in row_dict:
            row_dict["index"] = idx
        designs.append(
            design_from_margin_row(
                row_dict,
                j1_area_um2=j1_area_um2,
                j1_diameter_um=j1_diameter_um,
                j3_area_scale=j3_area_scale,
                allow_fallback_bias_range=allow_fallback_bias_range,
                fallback_bias_scale_span=fallback_bias_scale_span,
                source_row_index=source_idx,
            )
        )
    return designs


# Backward-compatible alias for notebooks that still call sweep_df_to_designs.
sweep_df_to_designs = margin_df_to_designs


# -----------------------------------------------------------------------------
# JTL nominal-bias loading helpers
# -----------------------------------------------------------------------------


def nominal_jtl_coupling_eta(
    design: DCSFQDesign,
    *,
    timing: CircuitTiming = CircuitTiming(),
    phi_dcsfq_out_rad: float = math.pi / 4.0,
) -> float:
    """Return normalized nominal current through LCPL due to phase mismatch.

    The analytic zero-input design convention uses phi_J3=pi/4.  The updated
    JTL default also sets phi_JTL=pi/4, so this helper should return zero for
    the intended nominal operating point.  Nonzero values indicate deliberate
    output loading, a non-pi/4 DCSFQ output phase, or an overridden JTL bias.
    """
    if not timing.include_jtl_stage:
        return 0.0
    ell_couple = 0.5 * (float(design.ell_1) + float(design.ell_2))
    return normalized_lcpl_current_from_phase_mismatch(
        phi_dcsfq_out_rad=phi_dcsfq_out_rad,
        phi_jtl_rad=timing.resolved_jtl_bias_phase_rad(),
        ell_couple=ell_couple,
    )


# -----------------------------------------------------------------------------
# Input tests from margin_df
# -----------------------------------------------------------------------------


def input_test_spec_from_margin_row(
    row: Mapping[str, Any],
    design: DCSFQDesign,
    process: ProcessModel,
    *,
    input_guard: float = 0.10,
) -> InputTestSpec:
    """Get below/above-threshold input currents from margin_df if available.

    If explicit low/high input test amplitudes are absent, use
    eta_i_threshold*(1 +/- input_guard).
    """
    ic_ref = design.ic_ref_a(process)
    threshold_a = design.input_threshold_a(process)

    low_a = _first_present(row, _INPUT_LOW_A, None)
    high_a = _first_present(row, _INPUT_HIGH_A, None)
    if low_a is not None and high_a is not None:
        return InputTestSpec(_as_float(low_a), _as_float(high_a), threshold_a)

    low_eta = _first_present(row, _INPUT_LOW_ETA, None)
    high_eta = _first_present(row, _INPUT_HIGH_ETA, None)
    if low_eta is not None and high_eta is not None:
        return InputTestSpec(_as_float(low_eta) * ic_ref, _as_float(high_eta) * ic_ref, threshold_a)

    return InputTestSpec(
        low_iin_a=threshold_a * (1.0 - input_guard),
        high_iin_a=threshold_a * (1.0 + input_guard),
        threshold_a=threshold_a,
    )



# -----------------------------------------------------------------------------
# Bias-dependent analytic input threshold
# -----------------------------------------------------------------------------


def _bisect_root(func: Callable[[float], float], a: float, b: float, *, tol: float = 1e-13, max_iter: int = 120) -> float:
    """Small dependency-free bisection helper."""
    fa = float(func(a))
    fb = float(func(b))
    if abs(fa) <= tol:
        return float(a)
    if abs(fb) <= tol:
        return float(b)
    if fa * fb > 0:
        raise ValueError("Bisection interval does not bracket a root")
    lo, hi = float(a), float(b)
    flo, fhi = fa, fb
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = float(func(mid))
        if abs(fm) <= tol or abs(hi - lo) <= tol:
            return float(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return float(0.5 * (lo + hi))


def _scan_roots(
    func: Callable[[float], float],
    lo: float,
    hi: float,
    *,
    n_grid: int = 2001,
    tol: float = 1e-11,
) -> list[float]:
    """Find real roots in [lo, hi] by scan + bisection."""
    xs = np.linspace(float(lo), float(hi), int(n_grid))
    ys = np.array([float(func(x)) for x in xs], dtype=float)
    roots: list[float] = []

    finite = np.isfinite(ys)
    for i in range(len(xs) - 1):
        if not (finite[i] and finite[i + 1]):
            continue
        x0, x1 = float(xs[i]), float(xs[i + 1])
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if abs(y0) <= tol:
            roots.append(x0)
        if y0 * y1 < 0:
            try:
                roots.append(_bisect_root(func, x0, x1, tol=tol))
            except ValueError:
                pass
    if finite[-1] and abs(float(ys[-1])) <= tol:
        roots.append(float(xs[-1]))

    if not roots:
        return []
    return list(_unique_sorted(roots, ndigits=12))


def eta_i_critical_from_bias(
    eta_b_applied: float,
    *,
    alpha: float,
    ell_s: float,
    ell_1: float,
    ell_2: float,
    phi3_branch: str = "stable",
    phi3_preference: float = math.pi / 4.0,
    phi2_branch: str = "stable",
    root_search_span: tuple[float, float] = (-math.pi, math.pi),
    stable_span: tuple[float, float] = (-math.pi / 2.0, math.pi / 2.0),
    tol: float = 1e-10,
) -> CriticalInputSolution:
    r"""Compute the critical normalized input current at a given bias.

    The threshold is evaluated from the static DC-SFQ phase equations with the
    numerically observed/analytic critical condition

        phi_J1 = pi/2.

    With currents normalized to the J1 critical current and J2 area = 1/alpha,
    the static equations used here are

        eta_b = sin(phi1) + (1/alpha) sin(phi2) + sin(phi3)
        ell_1 [sin(phi1) + (1/alpha) sin(phi2)] + phi1
            = ell_2 sin(phi3) + phi3
        phi1 = phi2 + ell_s [eta_i + (1/alpha) sin(phi2)].

    Setting phi1 = pi/2 reduces the bias-loop equations to one scalar equation
    for phi3,

        phi3 + (ell_1 + ell_2) sin(phi3) = ell_1 eta_b + pi/2,

    followed by

        sin(phi2) = alpha [eta_b - 1 - sin(phi3)]
        eta_i_c = (pi/2 - phi2)/ell_s - (1/alpha) sin(phi2).

    The default branch selects a stable phi3 root with cos(phi3) >= 0 closest to
    pi/4.  This is the branch connected to the nominal zero-input operating
    point used in the present design flow.
    """
    alpha = float(alpha)
    ell_s = float(ell_s)
    ell_1 = float(ell_1)
    ell_2 = float(ell_2)
    eta_b_applied = float(eta_b_applied)
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if ell_s == 0:
        raise ValueError("ell_s must be nonzero to compute input threshold")

    phi1 = math.pi / 2.0
    ell_total = ell_1 + ell_2

    def f3(phi3: float) -> float:
        return float(phi3 + ell_total * math.sin(phi3) - (ell_1 * eta_b_applied + phi1))

    # Prefer the stable interval first.  If no root exists there, fall back to a
    # wider interval so the caller gets a useful diagnostic for pathological
    # points instead of a silent NaN.
    roots = _scan_roots(f3, stable_span[0], stable_span[1], tol=tol)
    if not roots:
        roots = _scan_roots(f3, root_search_span[0], root_search_span[1], tol=tol)
    if not roots:
        raise ValueError(
            "No phi3 root found for critical-input condition. "
            f"eta_b={eta_b_applied}, alpha={alpha}, ell_1={ell_1}, ell_2={ell_2}."
        )

    if phi3_branch == "stable":
        stable_roots = [r for r in roots if math.cos(r) >= -1e-10]
        candidates = stable_roots or roots
        phi3 = min(candidates, key=lambda r: abs(r - phi3_preference))
    elif phi3_branch == "closest":
        phi3 = min(roots, key=lambda r: abs(r - phi3_preference))
    elif phi3_branch == "lowest":
        phi3 = min(roots)
    elif phi3_branch == "highest":
        phi3 = max(roots)
    else:
        raise ValueError("phi3_branch must be 'stable', 'closest', 'lowest', or 'highest'")

    sin_phi3 = math.sin(phi3)
    sin_phi2 = alpha * (eta_b_applied - 1.0 - sin_phi3)
    if sin_phi2 > 1.0 + tol or sin_phi2 < -1.0 - tol:
        raise ValueError(
            "Critical-input condition gives nonphysical sin(phi2). "
            f"sin_phi2={sin_phi2}, eta_b={eta_b_applied}, phi3={phi3}."
        )
    sin_phi2 = min(1.0, max(-1.0, sin_phi2))

    if phi2_branch == "stable":
        phi2 = math.asin(sin_phi2)
    elif phi2_branch == "upper":
        phi2 = math.pi - math.asin(sin_phi2)
    elif phi2_branch == "lower":
        phi2 = -math.pi - math.asin(sin_phi2)
    else:
        raise ValueError("phi2_branch must be 'stable', 'upper', or 'lower'")

    eta_i = (phi1 - phi2) / ell_s - (1.0 / alpha) * sin_phi2
    return CriticalInputSolution(
        eta_i_critical=float(eta_i),
        eta_b_applied=eta_b_applied,
        phi1=phi1,
        phi2=float(phi2),
        phi3=float(phi3),
        sin_phi2=float(sin_phi2),
        sin_phi3=float(sin_phi3),
        alpha=alpha,
        ell_s=ell_s,
        ell_1=ell_1,
        ell_2=ell_2,
        residual_phi3=float(f3(phi3)),
    )


def effective_normalized_design_parameters(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    use_sampled_parameters: bool = True,
) -> dict[str, float]:
    """Return normalized bias and inductance parameters at one SPICE point.

    If use_sampled_parameters=True, the physical bias source is held fixed by
    the requested bias_scale while the normalized quantities are recomputed with
    the process-sampled Ic and L values.  This is the correct normalization for
    Monte-Carlo checks of the analytic threshold condition.
    """
    if not use_sampled_parameters:
        return {
            "alpha": float(design.alpha),
            "ell_s": float(design.ell_s),
            "ell_1": float(design.ell_1),
            "ell_2": float(design.ell_2),
            "eta_b_applied": float(design.eta_b) * float(bias_scale),
            "ic_ref_a": float(design.ic_ref_a(process)),
        }

    variation = variation or VariationModel()
    j1_local = float(sample.j1_jc_local)
    j2_local = float(sample.j2_jc_local)
    ic_sample = design.ic_ref_a(process) * float(sample.jc_scale) * j1_local
    if ic_sample <= 0:
        raise ValueError("Sampled Ic must be positive")
    # The bias current source in the SPICE deck is based on the nominal design
    # current.  In normalized sample units it is divided by the sampled J1 Ic.
    eta_b_sample = (design.nominal_bias_a(process) * float(bias_scale)) / ic_sample
    # Local J2 critical-current mismatch changes the effective relative J2 size.
    # Since the static threshold model is normalized to J1, 1/alpha_eff = Ic2/Ic1.
    alpha_eff = float(design.alpha) * j1_local / max(j2_local, 1e-30)
    ic_l_scale = float(sample.jc_scale) * j1_local * float(sample.l_scale)
    return {
        "alpha": float(alpha_eff),
        "ell_s": float(design.ell_s) * ic_l_scale * float(sample.ls_local),
        "ell_1": float(design.ell_1) * ic_l_scale * float(sample.l1_local),
        "ell_2": float(design.ell_2) * ic_l_scale * float(sample.l2_local),
        "eta_b_applied": float(eta_b_sample),
        "ic_ref_a": float(ic_sample),
    }


def input_test_spec_from_critical_condition(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    input_guard: float = 0.10,
    min_delta_eta: float = 1.0e-5,
    use_sampled_parameters: bool = True,
    phi3_branch: str = "stable",
    phi2_branch: str = "stable",
) -> InputTestSpec:
    """Return below/above input amplitudes for the current bias point.

    This is the v4 default input-spec function.  It recomputes eta_i_c at each
    bias point from the phi_J1=pi/2 critical condition, then places test inputs
    symmetrically around that threshold.
    """
    pars = effective_normalized_design_parameters(
        design,
        process=process,
        bias_scale=bias_scale,
        sample=sample,
        variation=variation,
        use_sampled_parameters=use_sampled_parameters,
    )
    sol = eta_i_critical_from_bias(
        pars["eta_b_applied"],
        alpha=pars["alpha"],
        ell_s=pars["ell_s"],
        ell_1=pars["ell_1"],
        ell_2=pars["ell_2"],
        phi3_branch=phi3_branch,
        phi2_branch=phi2_branch,
    )
    delta_eta = max(abs(sol.eta_i_critical) * float(input_guard), float(min_delta_eta))
    low_eta = sol.eta_i_critical - delta_eta
    high_eta = sol.eta_i_critical + delta_eta
    ic_ref = pars["ic_ref_a"]
    return InputTestSpec(
        low_iin_a=float(low_eta * ic_ref),
        high_iin_a=float(high_eta * ic_ref),
        threshold_a=float(sol.eta_i_critical * ic_ref),
        low_eta=float(low_eta),
        high_eta=float(high_eta),
        threshold_eta=float(sol.eta_i_critical),
        bias_scale=float(bias_scale),
        eta_b_applied=float(pars["eta_b_applied"]),
        source="phi_J1_pi_over_2",
    )


@dataclass(frozen=True)
class CriticalConditionInputSpecFactory:
    """Pickle-safe callable input-spec factory for multiprocessing sweeps.

    Earlier versions returned a nested closure from
    ``critical_condition_input_spec_factory``.  That worked in serial sweeps but
    failed with ``ProcessPoolExecutor`` because local closures are not pickleable
    on multiprocessing backends such as macOS spawn/forkserver.  This top-level
    dataclass is callable and carries exactly the same configuration, but it can
    be serialized and sent to worker processes.
    """

    input_guard: float = 0.10
    min_delta_eta: float = 1.0e-5
    use_sampled_parameters: bool = True
    phi3_branch: str = "stable"
    phi2_branch: str = "stable"

    def __call__(
        self,
        *,
        design: DCSFQDesign,
        process: ProcessModel,
        bias_scale: float,
        sample: ProcessSample = ProcessSample(),
        variation: Optional[VariationModel] = None,
    ) -> InputTestSpec:
        return input_test_spec_from_critical_condition(
            design,
            process=process,
            bias_scale=bias_scale,
            sample=sample,
            variation=variation,
            input_guard=self.input_guard,
            min_delta_eta=self.min_delta_eta,
            use_sampled_parameters=self.use_sampled_parameters,
            phi3_branch=self.phi3_branch,
            phi2_branch=self.phi2_branch,
        )


def critical_condition_input_spec_factory(
    *,
    input_guard: float = 0.10,
    min_delta_eta: float = 1.0e-5,
    use_sampled_parameters: bool = True,
    phi3_branch: str = "stable",
    phi2_branch: str = "stable",
) -> CriticalConditionInputSpecFactory:
    """Create a pickle-safe input-spec callable for margin/yield sweeps."""

    return CriticalConditionInputSpecFactory(
        input_guard=float(input_guard),
        min_delta_eta=float(min_delta_eta),
        use_sampled_parameters=bool(use_sampled_parameters),
        phi3_branch=str(phi3_branch),
        phi2_branch=str(phi2_branch),
    )


def resolve_input_spec(
    input_spec: Optional[InputSpecLike],
    *,
    design: DCSFQDesign,
    process: ProcessModel,
    bias_scale: float,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    input_guard: float = 0.10,
) -> InputTestSpec:
    """Resolve a static or callable input specification at one bias/sample point."""
    if input_spec is None:
        input_spec = critical_condition_input_spec_factory(input_guard=input_guard)
    if isinstance(input_spec, InputTestSpec):
        return input_spec
    if callable(input_spec):
        try:
            return input_spec(
                design=design,
                process=process,
                bias_scale=float(bias_scale),
                sample=sample,
                variation=variation,
            )
        except TypeError:
            # Backward-compatible callable form: f(design, process, bias_scale)
            return input_spec(design, process, float(bias_scale))
    raise TypeError("input_spec must be None, InputTestSpec, or a callable returning InputTestSpec")

# -----------------------------------------------------------------------------
# Netlist generation
# -----------------------------------------------------------------------------


def _resistor_local_z(sample: ProcessSample, resistor_name: str) -> float:
    key = str(resistor_name).strip().lower().replace("-", "_")
    attr = {
        "rbias": "rbias_local_z",
        "rin": "rin_local_z",
        "rjtlb1": "rjtlb1_local_z",
        "rjtlb2": "rjtlb2_local_z",
        "rsh1": "rsh1_local_z",
        "rsh2": "rsh2_local_z",
        "rsh3": "rsh3_local_z",
        "rsh4": "rsh4_local_z",
        "rsh5": "rsh5_local_z",
    }.get(key, "rbias_local_z")
    return float(getattr(sample, attr, 0.0))


def resistor_scale_for(
    process: ProcessModel,
    sample: ProcessSample,
    variation: Optional[VariationModel],
    *,
    role: str,
    resistor_name: str,
) -> float:
    """Return multiplicative scale for an explicit resistor.

    The global term is common to all resistors.  Its sigma is determined by
    the single wafer-level resistor process unless ``variation.sigma_resistor_global``
    is set explicitly.  The role argument is retained for call-site diagnostics
    and v8 compatibility, but it does not select a separate resistor process.
    """
    variation = variation or VariationModel()
    if not variation.include_resistor_variation:
        return 1.0
    sigma_global = variation.sigma_resistor_global
    if sigma_global is None:
        sigma_global = process.resistor_cv_for_role(role, variation.resistor_variation_scope)
    sigma_local = float(variation.sigma_resistor_local)
    scale = 1.0 + float(sigma_global) * float(sample.resistor_global_z) + sigma_local * _resistor_local_z(sample, resistor_name)
    clip = variation.resistor_clip_min_scale if variation.resistor_clip_min_scale is not None else variation.clip_min_scale
    return max(float(clip), float(scale))


def resistor_variation_metadata(process: ProcessModel, sample: ProcessSample, variation: Optional[VariationModel]) -> dict[str, float | str]:
    """Return diagnostic resistor process/scale metadata for result rows."""
    variation = variation or VariationModel()
    meta: dict[str, float | str] = {
        "resistor_variation_enabled": bool(variation.include_resistor_variation),
        "resistor_variation_scope": str(variation.resistor_variation_scope),
        "resistor_process": process.resistor_process_name_for_role("any"),
        # Compatibility aliases retained from v8.  They are intentionally all
        # identical because one wafer has one resistor process.
        "bias_resistor_process": process.resistor_process_name_for_role("bias"),
        "input_resistor_process": process.resistor_process_name_for_role("input"),
        "jtl_bias_resistor_process": process.resistor_process_name_for_role("jtl_bias"),
        "shunt_resistor_process": process.resistor_process_name_for_role("shunt"),
        "rbias_scale": resistor_scale_for(process, sample, variation, role="bias", resistor_name="rbias"),
        "rin_scale": resistor_scale_for(process, sample, variation, role="input", resistor_name="rin"),
        "rjtlb1_scale": resistor_scale_for(process, sample, variation, role="jtl_bias", resistor_name="rjtlb1"),
        "rjtlb2_scale": resistor_scale_for(process, sample, variation, role="jtl_bias", resistor_name="rjtlb2"),
        "rsh1_scale": resistor_scale_for(process, sample, variation, role="shunt", resistor_name="rsh1"),
        "rsh2_scale": resistor_scale_for(process, sample, variation, role="shunt", resistor_name="rsh2"),
        "rsh3_scale": resistor_scale_for(process, sample, variation, role="shunt", resistor_name="rsh3"),
        "rsh4_scale": resistor_scale_for(process, sample, variation, role="shunt", resistor_name="rsh4"),
        "rsh5_scale": resistor_scale_for(process, sample, variation, role="shunt", resistor_name="rsh5"),
    }
    return meta


def _sampled_model_and_inductors(
    design: DCSFQDesign,
    process: ProcessModel,
    sample: ProcessSample,
    variation: Optional[VariationModel],
) -> dict[str, float]:
    variation = variation or VariationModel()
    # The shared model follows global Jc variation.  Per-junction local Jc
    # mismatch is applied to B-element ``ics=`` instance values so relative JJ
    # sizes vary locally without changing the shared barrier model.
    ic_ref = design.ic_ref_a(process) * sample.jc_scale
    cap_ref = design.cap_ref_f(process) * (sample.jc_scale if variation.cap_tracks_jc else 1.0)
    lvals = design.l_values_h(process)
    l1_h = lvals["l1_h"] * sample.l_scale * sample.l1_local
    l2_h = lvals["l2_h"] * sample.l_scale * sample.l2_local
    ls_h = lvals["ls_h"] * sample.l_scale * sample.ls_local
    ell_total = float(design.ell_1) + float(design.ell_2)
    l_total_h = dimless_ell_to_henry(ell_total, design.ic_ref_a(process)) * sample.l_scale
    return {
        "ic_ref_a": ic_ref,
        "cap_ref_f": cap_ref,
        "ls_h": ls_h,
        "l1_h": l1_h,
        "l2_h": l2_h,
        "l_total_h": l_total_h,
        "l_couple_h": 0.5 * l_total_h,
        "l_jtl_h": l_total_h,
    }


def _jj_model_line_single(name: str, icrit_a: float, cap_f: float, process: ProcessModel) -> str:
    """Single WRSpice JJ model shared by all junction instances.

    WRSpice separates JJ model parameters from B-element instance parameters.
    The model defines the reference junction and accepts parameters such as
    ``icrit``, ``cap``, ``rn``/``rnorm``, ``rsub``/``r0``, and ``vg``/``vgap``.
    Individual junction sizes are set on each B element with the WRSpice
    instance parameter ``ics``.

    MIT LL's model-guide subgap resistance ``Rsg`` maps to WRSpice ``rsub``
    or ``r0``.  ``rsg`` is not a valid WRSpice JJ model parameter, and
    ``area`` is not a valid JJ model parameter.  Explicit external R-L shunts
    are placed outside the JJ element when ``include_external_shunts`` is true.
    """
    rn_ref = process.icrn_v / float(icrit_a)
    rsub_ref = process.rsg_over_rn * rn_ref
    params = [
        f"level={int(process.level)}",
        "rtype=1",
        "cct=1",
        f"icrit={_fmt_spice(icrit_a)}",
        f"cap={_fmt_spice(cap_f)}",
        f"rn={_fmt_spice(rn_ref)}",
        f"rsub={_fmt_spice(rsub_ref)}",
        f"vg={_fmt_spice(process.gap_voltage_v)}",
        "cmu=0",
        "gmu=0",
    ]
    if not process.include_external_shunts:
        # Legacy compact-shunt mode: WRSpice computes the shunt resistance
        # from vshunt/ics.  The transient-validation flow normally uses
        # explicit RSH/LSH branches instead.
        params.append(f"vshunt={_fmt_spice(process.vshunt_for(icrit_a, cap_f))}")
        if process.rsub_ohm is not None:
            params.append(f"rsub={_fmt_spice(process.rsub_ohm)}")
        if process.lsh0_h is not None:
            params.append(f"lsh0={_fmt_spice(process.lsh0_h)}")
        if process.lsh1_h is not None:
            params.append(f"lsh1={_fmt_spice(process.lsh1_h)}")
    return f".model {name} jj(" + ", ".join(params) + ")"




def jj_local_jc_scale_for(sample: ProcessSample, name: str) -> float:
    """Return local JJ critical-current mismatch scale for one junction instance."""
    key = str(name).strip().lower().replace("-", "_")
    attr = {
        "1": "j1_jc_local", "j1": "j1_jc_local", "b1": "j1_jc_local",
        "2": "j2_jc_local", "j2": "j2_jc_local", "b2": "j2_jc_local",
        "3": "j3_jc_local", "j3": "j3_jc_local", "b3": "j3_jc_local",
        "4": "jtl1_jc_local", "jtl1": "jtl1_jc_local", "b4": "jtl1_jc_local",
        "5": "jtl2_jc_local", "jtl2": "jtl2_jc_local", "b5": "jtl2_jc_local",
    }.get(key, "j1_jc_local")
    return float(getattr(sample, attr, 1.0))

def _series_shunt_lines(name: str, pnode: str, nnode: str, rsh_ohm: float, lsh_h: float) -> list[str]:
    """Return a series R-L external shunt branch from pnode to nnode."""
    mid = f"nsh_{name}"
    if lsh_h > 0:
        return [
            f"RSH_{name} {pnode} {mid} {_fmt_spice(rsh_ohm)}",
            f"LSH_{name} {mid} {nnode} {_fmt_spice(lsh_h)}",
        ]
    return [f"RSH_{name} {pnode} {nnode} {_fmt_spice(rsh_ohm)}"]


def _junction_instance_with_shunt(
    name: str,
    pnode: str,
    nnode: str,
    model: str,
    *,
    area_scale: float,
    design: DCSFQDesign,
    process: ProcessModel,
    ic_ref_a: Optional[float] = None,
    damping_multiplier: float = 1.0,
    beta_c_override: Optional[float] = None,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
) -> list[str]:
    try:
        phase_node = 100 + int(name)
    except ValueError:
        phase_node = 100 + sum(ord(ch) for ch in name) % 900
    # WRSpice B-element instance parameter `ics` is the physical critical
    # current of this junction instance.  Use the sampled reference Ic when
    # Monte Carlo Jc variation is active, not just the nominal design Ic.
    ics_base = (design.ic_ref_a(process) if ic_ref_a is None else float(ic_ref_a)) * float(area_scale)
    ics_a = ics_base * jj_local_jc_scale_for(sample, name)
    lines = [f"B{name} {pnode} {nnode} {phase_node} {model} ics={_fmt_spice(ics_a)}"]
    if process.include_external_shunts:
        rsh = process.external_shunt_resistance_for_area(
            area_scale,
            j1_area_um2=design.j1_area_um2,
            damping_multiplier=damping_multiplier,
            beta_c_override=beta_c_override,
        )
        rscale = resistor_scale_for(process, sample, variation, role="shunt", resistor_name=f"rsh{name}")
        lsh = process.shunt_inductance_for_resistance(rsh)
        # Shunt-inductance variation is tied to the resistor variation because
        # this inductance is the kinetic/geometric inductance of the physical
        # shunt-resistor branch rather than a separate superconducting inductor.
        lines += _series_shunt_lines(name, pnode, nnode, rsh * rscale, lsh * rscale)
    return lines


def render_dcsfq_netlist(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    iin_a: float,
    bias_scale: float = 1.0,
    timing: CircuitTiming = CircuitTiming(),
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    output_file: str = "{output_file}",
    title: Optional[str] = None,
    save_all: bool = False,
) -> str:
    """Render a WRSpice transient netlist for one DC-SFQ threshold test.

    Bias and input are voltage-source/resistor driven.  The main bias resistor
    is sized so that VBIAS=Vgap sources the nominal design bias current.  The
    input source drives a 50-ohm resistor by default, so Vin=Iin*Rin.

    The output stage is a two-junction JTL by default:

        DCSFQ J3 node -- Lc=ell_total/2 -- JTL1 -- Ljtl=ell_total -- JTL2.

    JTL junctions use the same critical current as J1/J3.  J2 uses ics=Icrit/alpha and its
    external shunt uses process.omega to control damping.
    """
    vals = _sampled_model_and_inductors(design, process, sample, variation)
    ibias_nom_a = design.nominal_bias_a(process)
    if ibias_nom_a <= 0:
        raise ValueError("Nominal design bias current must be positive")
    rbias_scale = resistor_scale_for(process, sample, variation, role="bias", resistor_name="rbias")
    rin_scale = resistor_scale_for(process, sample, variation, role="input", resistor_name="rin")
    rbias_nom_ohm = timing.bias_voltage_v / ibias_nom_a
    rbias_ohm = rbias_nom_ohm * rbias_scale
    rin_ohm = float(timing.input_resistance_ohm) * rin_scale
    vbias_v = timing.bias_voltage_v * float(bias_scale)
    # Input sweep coordinates are nominal commanded currents.  With resistor
    # variation enabled, the voltage source is unchanged and the actual input
    # current is approximately iin_a/rin_scale.
    vin_high_v = float(iin_a) * float(timing.input_resistance_ohm)
    title = title or f"DC-SFQ transient threshold design {design.design_id}"

    save_vecs = "v(n1) v(n2) v(n3) v(jtl1) v(jtl2) v(out) v(vin) v(vbias) v(nb) i(VSENSE_RBIAS) i(VSENSE_RIN)"
    if save_all:
        save_vecs = ""

    lines: list[str] = [
        f"* {title}",
        "* Generated by dcsfq_wrspice_flow_v14.py",
        "* MITLL-style JJ model: one barrier model, explicit external R/L shunts.",
        "* J2 damping uses Omega through R_T,J2 = R_T,J1/Omega.",
        f".tran {_fmt_spice(timing.tstep_s)} {_fmt_spice(timing.tstop_s)} uic",
        f".options maxdata={int(timing.maxdata)}",
        "",
        "* Voltage-source/resistor bias and input drive",
        f"VBIAS vbias_src 0 pwl(0 0 {_fmt_spice(timing.bias_ramp_s)} {_fmt_spice(vbias_v)})",
        "* Zero-volt sense source in series with RBIAS; i(VSENSE_RBIAS) is the RBIAS branch current.",
        "VSENSE_RBIAS vbias_src vbias 0",
        f"* RBIAS resistor process = {process.resistor_process_name_for_role('any')} (wafer-level), scale = {_fmt_spice(rbias_scale)}",
        f"RBIAS vbias nb {_fmt_spice(rbias_ohm)}",
        f"VIN vin_src 0 pulse(0 {_fmt_spice(vin_high_v)} {_fmt_spice(timing.input_delay_s)} "
        f"{_fmt_spice(timing.input_rise_s)} {_fmt_spice(timing.input_fall_s)} "
        f"{_fmt_spice(timing.input_width_s)} {_fmt_spice(timing.input_period_s)})",
        f"* RIN resistor process = {process.resistor_process_name_for_role('any')} (wafer-level), scale = {_fmt_spice(rin_scale)}",
        "* Zero-volt sense source in series with RIN; i(VSENSE_RIN) is the RIN branch current.",
        "VSENSE_RIN vin_src vin 0",
        f"RIN vin n2 {_fmt_spice(rin_ohm)}",
        "",
        "* Analytic DC-SFQ topology",
        f"L1 nb n1 {_fmt_spice(vals['l1_h'])}",
        f"L2 nb n3 {_fmt_spice(vals['l2_h'])}",
        f"LS n2 0 {_fmt_spice(vals['ls_h'])}",
    ]

    lines += _junction_instance_with_shunt("1", "n1", "0", "jj_dcsfq", area_scale=design.j1_area_scale, design=design, process=process, ic_ref_a=vals["ic_ref_a"], sample=sample, variation=variation)
    lines += _junction_instance_with_shunt("2", "n1", "n2", "jj_dcsfq", area_scale=design.j2_area_scale, design=design, process=process, ic_ref_a=vals["ic_ref_a"], damping_multiplier=process.omega, sample=sample, variation=variation)
    lines += _junction_instance_with_shunt("3", "n3", "0", "jj_dcsfq", area_scale=design.j3_area_scale, design=design, process=process, ic_ref_a=vals["ic_ref_a"], sample=sample, variation=variation)

    if timing.include_jtl_stage:
        jtl_bias_eta = timing.resolved_jtl_bias_eta()
        jtl_bias_phase = timing.resolved_jtl_bias_phase_rad()
        jtl_bias_a = jtl_bias_eta * vals["ic_ref_a"]
        if jtl_bias_a <= 0:
            raise ValueError("JTL bias current must be positive")
        rjtl_nom_ohm = timing.bias_voltage_v / jtl_bias_a
        rjtlb1_scale = resistor_scale_for(process, sample, variation, role="jtl_bias", resistor_name="rjtlb1")
        rjtlb2_scale = resistor_scale_for(process, sample, variation, role="jtl_bias", resistor_name="rjtlb2")
        rjtlb1_ohm = rjtl_nom_ohm * rjtlb1_scale
        rjtlb2_ohm = rjtl_nom_ohm * rjtlb2_scale
        jtl_bias_node = "vbias" if timing.jtl_bias_scale_with_main_bias else "vbias_jtl"
        if not timing.jtl_bias_scale_with_main_bias:
            lines += [
                "",
                "* Fixed JTL bias supply",
                f"VBIASJTL vbias_jtl 0 pwl(0 0 {_fmt_spice(timing.bias_ramp_s)} {_fmt_spice(timing.bias_voltage_v)})",
            ]
        scale_note = "scales with main bias source" if timing.jtl_bias_scale_with_main_bias else "held fixed while main DCSFQ bias is swept"
        lines += [
            "",
            "* Two-junction JTL output stage",
            f"* JTL static bias phase target = {_fmt_spice(jtl_bias_phase)} rad, eta = sin(phi) = {_fmt_spice(jtl_bias_eta)} ({scale_note})",
            "* At nominal DCSFQ bias with phi_J3=pi/4, phi_JTL=pi/4 makes I(LCPL)=0 before a pulse arrives.",
            f"LCPL n3 jtl1 {_fmt_spice(vals['l_couple_h'])}",
            f"LJTL jtl1 jtl2 {_fmt_spice(vals['l_jtl_h'])}",
            f"* RJTLB resistor process = {process.resistor_process_name_for_role('any')} (wafer-level), scales = {_fmt_spice(rjtlb1_scale)}, {_fmt_spice(rjtlb2_scale)}",
            f"RJTLB1 {jtl_bias_node} jtl1 {_fmt_spice(rjtlb1_ohm)}",
            f"RJTLB2 {jtl_bias_node} jtl2 {_fmt_spice(rjtlb2_ohm)}",
        ]
        # JTL receiver junctions are intentionally kept at beta_c=1 even when
        # the DCSFQ device beta_c is being swept.
        lines += _junction_instance_with_shunt("4", "jtl1", "0", "jj_dcsfq", area_scale=1.0, design=design, process=process, ic_ref_a=vals["ic_ref_a"], beta_c_override=1.0, sample=sample, variation=variation)
        lines += _junction_instance_with_shunt("5", "jtl2", "0", "jj_dcsfq", area_scale=1.0, design=design, process=process, ic_ref_a=vals["ic_ref_a"], beta_c_override=1.0, sample=sample, variation=variation)
        lines += [
            f"LOUT jtl2 out {_fmt_spice(timing.l_output_h)}",
            f"ROUT out 0 {_fmt_spice(timing.output_load_resistance_ohm)}",
        ]
    else:
        lines += [
            "",
            "* Passive output monitor",
            f"LOUT n3 out {_fmt_spice(timing.l_output_h)}",
            f"ROUT out 0 {_fmt_spice(timing.output_load_resistance_ohm)}",
        ]

    lines += [
        "",
        _jj_model_line_single("jj_dcsfq", vals["ic_ref_a"], vals["cap_ref_f"], process),
        "",
        ".control",
        "run",
        "set filetype=binary",
        f"write {output_file}" + (f" {save_vecs}" if save_vecs else ""),
        ".endc",
        "",
    ]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# WRSpice execution and waveform classification
# -----------------------------------------------------------------------------# -----------------------------------------------------------------------------
# WRSpice execution and waveform classification
# -----------------------------------------------------------------------------


def run_wrspice_netlist(
    netlist: str,
    *,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    work_dir: Optional[str | os.PathLike[str]] = None,
    save_file: bool = False,
) -> pd.DataFrame:
    """Run one rendered netlist through pyWRspice and return a DataFrame."""
    if pywrspice_path is not None:
        import sys

        p = str(pywrspice_path)
        if p not in sys.path:
            sys.path.insert(0, p)

    from pyWRspice import simulation  # imported lazily

    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="dcsfq_wrspice_")
    engine = simulation.WRWrapper(command=wrspice_command, work_dir=str(work_dir))
    raw = engine.run(netlist, read_raw=True, save_file=save_file)
    return raw.to_df()


def _waveform_time(df: pd.DataFrame, time_col: str = "time") -> np.ndarray:
    if time_col not in df.columns:
        raise KeyError(f"Missing {time_col!r}. Available columns: {list(df.columns)}")
    return np.asarray(df[time_col], dtype=float)


def _node_voltage(df: pd.DataFrame, node: str) -> np.ndarray:
    col = f"v({node})"
    if col not in df.columns:
        return np.zeros(len(df), dtype=float)
    return np.asarray(df[col], dtype=float)


def _find_column_case_insensitive(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    lower = {str(c).lower(): str(c) for c in df.columns}
    for cand in candidates:
        if str(cand).lower() in lower:
            return lower[str(cand).lower()]
    # WRSpice/raw parsers can vary branch-current vector names.  Try a soft
    # contains match after removing punctuation.
    def norm(x: str) -> str:
        return ''.join(ch for ch in str(x).lower() if ch.isalnum())
    norm_cols = {norm(c): str(c) for c in df.columns}
    for cand in candidates:
        nc = norm(cand)
        if nc in norm_cols:
            return norm_cols[nc]
    return None


def _branch_current(
    df: pd.DataFrame,
    *,
    sense_name: str,
    high_node: str,
    low_node: str,
    resistance_ohm: float,
) -> np.ndarray:
    """Return branch current, preferring saved sense-source current.

    The fallback computes (V(high_node)-V(low_node))/R from saved node
    voltages.  This keeps the work calculation usable if a WRSpice/pyWRspice
    version names branch currents differently or omits them from the raw file.
    """
    candidates = [
        f"i({sense_name})", f"i({sense_name.lower()})", f"i({sense_name.upper()})",
        f"{sense_name}#branch", f"{sense_name.lower()}#branch", f"{sense_name.upper()}#branch",
        f"@{sense_name}[i]", f"@{sense_name.lower()}[i]",
    ]
    col = _find_column_case_insensitive(df, candidates)
    if col is not None:
        return np.asarray(df[col], dtype=float)
    r = float(resistance_ohm)
    if r <= 0:
        return np.zeros(len(df), dtype=float)
    return (_node_voltage(df, high_node) - _node_voltage(df, low_node)) / r


def pulse_work_metrics(
    df: pd.DataFrame,
    *,
    timing: CircuitTiming,
    design: DCSFQDesign,
    process: ProcessModel,
    rbias_ohm: float,
    rin_ohm: float,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    time_col: str = "time",
) -> dict[str, float]:
    """Integrate source work delivered at nb and n2 during the input pulse.

    Work is evaluated over the active input pulse interval
    ``input_delay`` through ``input_delay + rise + width + fall``.  The returned
    fields include signed work and absolute work in joules, plus normalization
    by nominal ``Ic_base * Phi0`` for the design.
    """
    try:
        t = _waveform_time(df, time_col)
    except Exception:
        return {}
    t0 = float(timing.input_delay_s)
    t1 = float(timing.input_delay_s + timing.input_rise_s + timing.input_width_s + timing.input_fall_s)
    mask = (t >= t0) & (t <= t1)
    if np.count_nonzero(mask) < 2:
        return {
            "pulse_work_t0_s": t0, "pulse_work_t1_s": t1,
            "work_nb_j": 0.0, "abs_work_nb_j": 0.0,
            "work_n2_j": 0.0, "abs_work_n2_j": 0.0,
            "work_total_j": 0.0, "abs_work_total_j": 0.0,
            "ic_phi0_ref_j": float(design.ic_ref_a(process) * PHI0),
        }
    tw = t[mask]
    vnb = _node_voltage(df, "nb")[mask]
    vn2 = _node_voltage(df, "n2")[mask]
    irbias = _branch_current(df, sense_name="VSENSE_RBIAS", high_node="vbias", low_node="nb", resistance_ohm=rbias_ohm)[mask]
    irin = _branch_current(df, sense_name="VSENSE_RIN", high_node="vin", low_node="n2", resistance_ohm=rin_ohm)[mask]
    p_nb = irbias * vnb
    p_n2 = irin * vn2
    w_nb = float(np.trapezoid(p_nb, tw))
    w_n2 = float(np.trapezoid(p_n2, tw))
    aw_nb = float(np.trapezoid(np.abs(p_nb), tw))
    aw_n2 = float(np.trapezoid(np.abs(p_n2), tw))
    e0 = float(design.ic_ref_a(process) * PHI0)
    if e0 <= 0:
        e0 = np.nan
    return {
        "pulse_work_t0_s": t0,
        "pulse_work_t1_s": t1,
        "rbias_ohm": float(rbias_ohm),
        "rin_ohm": float(rin_ohm),
        "ic_phi0_ref_j": e0,
        "work_nb_j": w_nb,
        "abs_work_nb_j": aw_nb,
        "work_n2_j": w_n2,
        "abs_work_n2_j": aw_n2,
        "work_total_j": w_nb + w_n2,
        "abs_work_total_j": aw_nb + aw_n2,
        "work_nb_ic_phi0": float(w_nb / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_nb_ic_phi0": float(aw_nb / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "work_n2_ic_phi0": float(w_n2 / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_n2_ic_phi0": float(aw_n2 / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "work_total_ic_phi0": float((w_nb + w_n2) / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_total_ic_phi0": float((aw_nb + aw_n2) / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
    }


def drive_resistor_values(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    timing: CircuitTiming,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
) -> dict[str, float]:
    """Return actual RBIAS/RIN values used by the rendered deck."""
    rbias_scale = resistor_scale_for(process, sample, variation, role="bias", resistor_name="rbias")
    rin_scale = resistor_scale_for(process, sample, variation, role="input", resistor_name="rin")
    rbias_nom_ohm = float(timing.bias_voltage_v) / max(float(design.nominal_bias_a(process)), 1e-300)
    return {
        "rbias_ohm": rbias_nom_ohm * rbias_scale,
        "rin_ohm": float(timing.input_resistance_ohm) * rin_scale,
    }


def junction_voltage(df: pd.DataFrame, junction: str) -> np.ndarray:
    """Return voltage across a named junction/output branch from saved nodes."""
    key = junction.lower().replace("_", "")
    if key in {"j1", "b1", "1"}:
        return _node_voltage(df, "n1")
    if key in {"j2", "b2", "2"}:
        return _node_voltage(df, "n1") - _node_voltage(df, "n2")
    if key in {"j3", "b3", "3", "dcsfqout"}:
        return _node_voltage(df, "n3")
    if key in {"jtl1", "b4", "4"}:
        return _node_voltage(df, "jtl1")
    if key in {"jtl2", "b5", "5", "output"}:
        return _node_voltage(df, "jtl2")
    if key in {"out", "load"}:
        return _node_voltage(df, "out")
    col = junction if junction in df.columns else f"v({junction})"
    if col in df.columns:
        return np.asarray(df[col], dtype=float)
    raise KeyError(f"Unknown junction/voltage expression {junction!r}")


def sfq_pulse_count(
    df: pd.DataFrame,
    *,
    voltage_col: str = "v(n3)",
    time_col: str = "time",
    t_min_s: Optional[float] = None,
    t_max_s: Optional[float] = None,
    polarity: str = "positive",
) -> float:
    """Estimate the number of SFQ pulses from voltage area / Phi0.

    This legacy helper is retained for simple output-pulse checks.  New DCSFQ
    transient validation should generally use extract_switching_events() and
    classify_edge_switching_response().
    """
    if voltage_col in df.columns:
        v = np.asarray(df[voltage_col], dtype=float)
    else:
        v = junction_voltage(df, voltage_col)
    t = _waveform_time(df, time_col)
    mask = np.ones_like(t, dtype=bool)
    if t_min_s is not None:
        mask &= t >= t_min_s
    if t_max_s is not None:
        mask &= t <= t_max_s
    t = t[mask]
    v = v[mask]
    if len(t) < 2:
        return 0.0
    if polarity == "positive":
        vv = np.clip(v, 0.0, None)
    elif polarity == "negative":
        vv = np.clip(-v, 0.0, None)
    elif polarity == "abs":
        vv = np.abs(v)
    elif polarity == "signed":
        vv = v
    else:
        raise ValueError("polarity must be 'positive', 'negative', 'abs', or 'signed'")
    return float(np.trapezoid(vv, t) / PHI0)



PULSE_STAGE_ORDER = ("before", "ramp_up", "hold", "ramp_down", "after")
PULSE_STAGE_INDEX = {name: i for i, name in enumerate(PULSE_STAGE_ORDER)}
DEFAULT_SWITCHING_JUNCTIONS = ("j1", "j2", "j3", "jtl1", "jtl2")


def pulse_stage_windows(timing: CircuitTiming) -> dict[str, tuple[float, float]]:
    """Return the five pulse-stage windows requested for transient validation.

    The stage boundaries are derived directly from the input PULSE source:
    before, ramp_up, hold, ramp_down, and after.  These exact windows make the
    resulting DataFrame useful for diagnosing early, late, missing, or extra
    switching events.
    """
    t0 = 0.0
    rise0 = float(timing.input_delay_s)
    rise1 = rise0 + float(timing.input_rise_s)
    hold1 = rise1 + float(timing.input_width_s)
    fall1 = hold1 + float(timing.input_fall_s)
    tstop = float(timing.tstop_s)
    return {
        "before": (t0, rise0),
        "ramp_up": (rise0, rise1),
        "hold": (rise1, hold1),
        "ramp_down": (hold1, fall1),
        "after": (fall1, tstop),
    }


def extract_stage_switching_counts(
    df: pd.DataFrame,
    *,
    timing: CircuitTiming = CircuitTiming(),
    junctions: Sequence[str] = DEFAULT_SWITCHING_JUNCTIONS,
    time_col: str = "time",
) -> pd.DataFrame:
    """Count SFQ voltage-area events for each junction in each pulse stage.

    Returns one row per (stage, junction).  The `count` column is the robust
    event count used by the classifiers.  The signed, positive, negative, and
    absolute Phi0 areas are retained to diagnose polarity errors and ringing.
    """
    t = _waveform_time(df, time_col)
    rows: list[dict[str, Any]] = []
    for stage, (t0, t1) in pulse_stage_windows(timing).items():
        for j in junctions:
            try:
                v = junction_voltage(df, j)
            except KeyError:
                continue
            vals = _window_flux_counts(t, v, t0, t1)
            rows.append({
                "stage": stage,
                "stage_index": PULSE_STAGE_INDEX[stage],
                "junction": j,
                "t0_s": float(t0),
                "t1_s": float(t1),
                **vals,
            })
    return pd.DataFrame(rows)


def _events_for_junction(events: pd.DataFrame, junction: str) -> pd.DataFrame:
    if events is None or len(events) == 0:
        return pd.DataFrame()
    return events[events["junction"] == junction]


def _stage_count(events: pd.DataFrame, junction: str, stage: str) -> float:
    sub = events[(events["junction"] == junction) & (events["stage"] == stage)] if len(events) else pd.DataFrame()
    return float(sub["count"].iloc[0]) if len(sub) else 0.0


def _total_count(events: pd.DataFrame, junction: str, stages: Optional[Sequence[str]] = None) -> float:
    sub = _events_for_junction(events, junction)
    if stages is not None and len(sub):
        sub = sub[sub["stage"].isin(tuple(stages))]
    return float(sub["count"].sum()) if len(sub) else 0.0


def _first_event_stage(events: pd.DataFrame, junction: str, *, threshold: float) -> Optional[str]:
    sub = _events_for_junction(events, junction)
    if len(sub) == 0:
        return None
    sub = sub.sort_values("stage_index")
    hit = sub[sub["count"] >= float(threshold)]
    if len(hit) == 0:
        return None
    return str(hit.iloc[0]["stage"])


def _first_event_stage_index(events: pd.DataFrame, junction: str, *, threshold: float) -> Optional[int]:
    stage = _first_event_stage(events, junction, threshold=threshold)
    return None if stage is None else PULSE_STAGE_INDEX[stage]


def _junction_stage_summary(events: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=["junction", "total_count", "first_stage", "first_stage_index"])
    for j in sorted(events["junction"].unique()):
        fs = _first_event_stage(events, j, threshold=threshold)
        rows.append({
            "junction": j,
            "total_count": _total_count(events, j),
            "first_stage": fs,
            "first_stage_index": None if fs is None else PULSE_STAGE_INDEX[fs],
            **{f"count_{st}": _stage_count(events, j, st) for st in PULSE_STAGE_ORDER},
        })
    return pd.DataFrame(rows)


def classify_dcsfq_stage_operation(
    df: pd.DataFrame,
    *,
    expected_pulse: bool = True,
    timing: CircuitTiming = CircuitTiming(),
    event_threshold: float = 0.95,
    require_no_before_events: bool = True,
    dcsfq_input_junction: str = "j1",
    storage_junction: str = "j2",
    output_junctions: Optional[Sequence[str]] = None,
    allow_alternative_j1_double_j2_suppressed: bool = True,
    max_output_count_exclusive: Optional[float] = None,
) -> dict[str, Any]:
    """Classify a transient using stage-resolved output-transmission counts.

    Version 10 intentionally decouples logical correctness from the detailed
    switching sequence of the internal DCSFQ junctions J1 and J2.  Those
    junctions are strongly affected by damping, shunt bleed, and numerical time
    resolution, and are therefore kept as diagnostics only.

    Above threshold, correct operation is defined by the transmitted output:
      * each output junction, by default J3/JTL1/JTL2, has no pre-pulse event
        if ``require_no_before_events`` is true;
      * each output junction integrates to at least ``event_threshold`` SFQ
        quanta during the pulse or after it, i.e. in ramp_up, hold, ramp_down,
        or after.  The default is 0.95 Phi0, not 0.5 Phi0, because fractional
        counts near 0.5 are not distinguishable from non-switching junctions
        in these WRSpice transients;
      * each output junction switches strictly less than twice over that same
        non-before window.

    Below threshold, correct operation means that the monitored output
    junctions do not emit a logical pulse during the non-before window.  J1/J2
    are still counted and returned in ``stage_summary`` for diagnostics, but
    they do not participate in pass/fail decisions.

    The legacy arguments ``dcsfq_input_junction``, ``storage_junction``, and
    ``allow_alternative_j1_double_j2_suppressed`` are retained for API
    compatibility.  They now only determine which internal junctions are
    monitored diagnostically.
    """
    if output_junctions is None:
        output_junctions = ("j3", "jtl1", "jtl2") if timing.include_jtl_stage else ("j3",)
    output_junctions = tuple(output_junctions)
    diagnostic_junctions = (dcsfq_input_junction, storage_junction)
    monitored = tuple(dict.fromkeys(tuple(diagnostic_junctions) + output_junctions))
    events = extract_stage_switching_counts(df, timing=timing, junctions=monitored)
    summary = _junction_stage_summary(events, threshold=event_threshold)

    active_stages = tuple(st for st in PULSE_STAGE_ORDER if st != "before")
    # The logical rule is literal: at least one output pulse, but strictly
    # fewer than two.  A tiny epsilon avoids accepting numerically integrated
    # two-pulse synthetic/test waveforms that evaluate to 1.999999999999.
    max_active_count = 2.0 if max_output_count_exclusive is None else float(max_output_count_exclusive)
    max_count_eps = 1e-6
    reasons: list[str] = []
    output_checks: list[dict[str, Any]] = []
    ok = True

    for j in output_junctions:
        before_count = _stage_count(events, j, "before")
        active_count = _total_count(events, j, stages=active_stages)
        total_count = _total_count(events, j)
        first_stage = _first_event_stage(events, j, threshold=event_threshold)

        if expected_pulse:
            has_output = active_count >= float(event_threshold)
            below_double = active_count < (float(max_active_count) - max_count_eps)
            no_before = (before_count < float(event_threshold)) or (not require_no_before_events)
            passed = bool(has_output and below_double and no_before)
            if not has_output:
                reasons.append(f"{j} did not transmit an output pulse during/after input; active_count={active_count:.3g}")
            if not below_double:
                reasons.append(f"{j} emitted two or more output pulses during/after input; active_count={active_count:.3g}")
            if not no_before:
                reasons.append(f"{j} switched before the input pulse; before_count={before_count:.3g}")
        else:
            # Below threshold, only the output train is constrained.  Internal
            # DCSFQ activity can still be inspected in the returned summary.
            no_output = active_count < float(event_threshold)
            no_before = (before_count < float(event_threshold)) or (not require_no_before_events)
            passed = bool(no_output and no_before)
            if not no_output:
                reasons.append(f"unexpected {j} output below threshold; active_count={active_count:.3g}")
            if not no_before:
                reasons.append(f"unexpected {j} pre-pulse switching below threshold; before_count={before_count:.3g}")

        ok = ok and passed
        output_checks.append({
            "junction": j,
            "before_count": float(before_count),
            "active_count": float(active_count),
            "total_count": float(total_count),
            "first_stage": first_stage,
            "first_stage_index": None if first_stage is None else PULSE_STAGE_INDEX[first_stage],
            "min_required_count": 0.0 if not expected_pulse else float(event_threshold),
            "max_allowed_active_count_exclusive": float(event_threshold) if not expected_pulse else float(max_active_count),
            "pass": bool(passed),
        })

    operation_mode = "output_transmitted_once" if (expected_pulse and ok) else ("no_output" if (not expected_pulse and ok) else "fail")
    return {
        "pass": bool(ok),
        "expected_pulse": bool(expected_pulse),
        "produced_pulse": bool(ok) if expected_pulse else False,
        "operation_mode": operation_mode,
        "classification_rule": "output_only_j3_jtl_once_min_0p95",
        "failure_reasons": reasons,
        "events": events,
        "stage_summary": summary,
        "output_checks": pd.DataFrame(output_checks),
        "pulse_count_phi0": float(events["count"].sum()) if len(events) else 0.0,
    }

def flatten_stage_result(result: Mapping[str, Any], *, include_stage_areas: bool = False) -> dict[str, Any]:
    """Flatten one simulation/classification result into DataFrame-friendly columns."""
    row: dict[str, Any] = {}
    scalar_keys = [
        "design_id", "bias_scale", "iin_a", "iin_eta", "input_threshold_a", "input_threshold_eta",
        "expected_pulse", "pass", "operation_mode", "pulse_count_phi0", "jc_scale", "l_scale",
        "ls_local", "l1_local", "l2_local", "beta_c", "omega", "sample_id",
        "j1_jc_local", "j2_jc_local", "j3_jc_local", "jtl1_jc_local", "jtl2_jc_local",
        "pulse_width_s", "pulse_width_ps", "tstop_s", "input_period_s",
        "pulse_work_t0_s", "pulse_work_t1_s", "rbias_ohm", "rin_ohm", "ic_phi0_ref_j",
        "work_nb_j", "abs_work_nb_j", "work_n2_j", "abs_work_n2_j",
        "work_total_j", "abs_work_total_j", "work_nb_ic_phi0", "abs_work_nb_ic_phi0",
        "work_n2_ic_phi0", "abs_work_n2_ic_phi0", "work_total_ic_phi0", "abs_work_total_ic_phi0",
        "error",
    ]
    for k in scalar_keys:
        if k in result:
            row[k] = result[k]
    reasons = result.get("failure_reasons", [])
    row["failure_reasons"] = "; ".join(map(str, reasons)) if isinstance(reasons, (list, tuple)) else str(reasons)

    summary = result.get("stage_summary")
    if isinstance(summary, pd.DataFrame) and len(summary):
        for _, r in summary.iterrows():
            j = str(r["junction"])
            row[f"{j}_total_count"] = float(r.get("total_count", np.nan))
            row[f"{j}_first_stage"] = r.get("first_stage", None)
            row[f"{j}_first_stage_index"] = r.get("first_stage_index", None)
            for st in PULSE_STAGE_ORDER:
                row[f"{j}_{st}_count"] = float(r.get(f"count_{st}", 0.0))

    output_checks = result.get("output_checks")
    if isinstance(output_checks, pd.DataFrame) and len(output_checks):
        for _, r in output_checks.iterrows():
            j = str(r["junction"])
            for k in ("before_count", "active_count", "total_count", "first_stage_index", "min_required_count", "max_allowed_active_count_exclusive"):
                row[f"{j}_output_{k}"] = float(r.get(k, np.nan)) if pd.notna(r.get(k, np.nan)) else np.nan
            row[f"{j}_output_first_stage"] = r.get("first_stage", None)
            row[f"{j}_output_check_pass"] = bool(r.get("pass", False))

    if include_stage_areas:
        events = result.get("events")
        if isinstance(events, pd.DataFrame) and len(events):
            for _, r in events.iterrows():
                prefix = f"{r['junction']}_{r['stage']}"
                for k in ("signed_phi0", "positive_phi0", "negative_phi0", "abs_phi0"):
                    row[f"{prefix}_{k}"] = float(r.get(k, np.nan))
    return row


def synthetic_waveform_from_stage_events(
    events: Sequence[tuple[str, str, float]],
    *,
    timing: CircuitTiming = CircuitTiming(),
    sigma_s: float = 0.7e-12,
    time_col: str = "time",
) -> pd.DataFrame:
    """Create a synthetic WRSpice-like waveform for classifier smoke tests.

    Each event tuple is (junction, stage, signed_count).  The generated voltage
    pulse has area signed_count*Phi0 and is centered in the selected stage.
    This helper does not replace WRSpice; it only validates post-processing.
    """
    t = np.arange(0.0, float(timing.tstop_s) + 0.5 * float(timing.tstep_s), float(timing.tstep_s))
    vj = {j: np.zeros_like(t) for j in DEFAULT_SWITCHING_JUNCTIONS}
    windows = pulse_stage_windows(timing)
    for junction, stage, count in events:
        if stage not in windows:
            raise ValueError(f"Unknown stage {stage!r}")
        if junction not in vj:
            vj[junction] = np.zeros_like(t)
        t0, t1 = windows[stage]
        center = 0.5 * (t0 + t1)
        if t1 <= t0:
            center = t0
        pulse = (float(count) * PHI0 / (float(sigma_s) * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((t - center) / float(sigma_s)) ** 2)
        vj[junction] += pulse

    # Convert desired junction voltages into saved node voltages compatible with junction_voltage().
    n1 = vj.get("j1", np.zeros_like(t))
    n2 = n1 - vj.get("j2", np.zeros_like(t))
    df = pd.DataFrame({
        time_col: t,
        "v(n1)": n1,
        "v(n2)": n2,
        "v(n3)": vj.get("j3", np.zeros_like(t)),
        "v(jtl1)": vj.get("jtl1", np.zeros_like(t)),
        "v(jtl2)": vj.get("jtl2", np.zeros_like(t)),
        "v(out)": vj.get("jtl2", np.zeros_like(t)),
        "v(vin)": np.zeros_like(t),
        "v(vbias)": np.zeros_like(t),
        "v(nb)": np.zeros_like(t),
        "i(VSENSE_RBIAS)": np.zeros_like(t),
        "i(VSENSE_RIN)": np.zeros_like(t),
    })
    return df


def edge_windows(timing: CircuitTiming) -> dict[str, tuple[float, float]]:
    """Return rising/falling input-edge analysis windows."""
    rise_t = float(timing.input_delay_s)
    fall_t = float(timing.input_delay_s + timing.input_rise_s + timing.input_width_s)
    pre = float(timing.edge_window_pre_s)
    post = float(timing.edge_window_post_s)
    return {
        "rising": (rise_t - pre, rise_t + post),
        "falling": (fall_t - pre, fall_t + post),
    }


def _window_flux_counts(t: np.ndarray, v: np.ndarray, t0: float, t1: float) -> dict[str, float]:
    mask = (t >= float(t0)) & (t <= float(t1))
    if np.count_nonzero(mask) < 2:
        return {"signed_phi0": 0.0, "abs_phi0": 0.0, "positive_phi0": 0.0, "negative_phi0": 0.0, "count": 0.0}
    tw = t[mask]
    vw = v[mask]
    signed = float(np.trapezoid(vw, tw) / PHI0)
    pos = float(np.trapezoid(np.clip(vw, 0.0, None), tw) / PHI0)
    neg = float(np.trapezoid(np.clip(-vw, 0.0, None), tw) / PHI0)
    absval = float(np.trapezoid(np.abs(vw), tw) / PHI0)
    # Signed area is robust against small ringing; max(pos,neg) handles edge
    # pulses whose polarity differs from the assumed sign.
    count = max(abs(signed), pos, neg)
    return {"signed_phi0": signed, "abs_phi0": absval, "positive_phi0": pos, "negative_phi0": neg, "count": count}


def extract_switching_events(
    df: pd.DataFrame,
    *,
    timing: CircuitTiming = CircuitTiming(),
    junctions: Sequence[str] = ("j1", "j2", "j3", "jtl1", "jtl2"),
    time_col: str = "time",
) -> pd.DataFrame:
    """Measure SFQ switching events in the rising/falling input-edge windows.

    Returns one row per junction per edge with signed, positive, negative, and
    absolute integrated voltage areas in units of Phi0.  The `count` column is
    the event count used by the classifier.
    """
    t = _waveform_time(df, time_col)
    rows: list[dict[str, Any]] = []
    for edge, (t0, t1) in edge_windows(timing).items():
        for j in junctions:
            try:
                v = junction_voltage(df, j)
            except KeyError:
                continue
            vals = _window_flux_counts(t, v, t0, t1)
            rows.append({"edge": edge, "junction": j, "t0_s": t0, "t1_s": t1, **vals})
    return pd.DataFrame(rows)


def _count_close(x: float, target: float, tol: float) -> bool:
    return abs(float(x) - float(target)) <= float(tol)


def classify_edge_switching_response(
    df: pd.DataFrame,
    *,
    expected_pulse: bool,
    timing: CircuitTiming = CircuitTiming(),
    required_switch_junctions: Sequence[str] = ("j1", "j2"),
    required_output_junctions: Optional[Sequence[str]] = None,
    event_count_tolerance: Optional[float] = None,
) -> dict[str, Any]:
    """Backward-compatible edge-window wrapper.

    The current logical pass/fail definition is output-transmission based, so
    this wrapper delegates to ``classify_dcsfq_stage_operation`` and ignores
    the old internal ``required_switch_junctions`` constraint.  The edge-count
    extractor remains available separately for diagnostic use.
    """
    if required_output_junctions is None:
        required_output_junctions = ("j3", "jtl1", "jtl2") if timing.include_jtl_stage else ("j3",)
    return classify_dcsfq_stage_operation(
        df,
        expected_pulse=expected_pulse,
        timing=timing,
        output_junctions=required_output_junctions,
    )

def classify_threshold_response(
    df: pd.DataFrame,
    *,
    expected_pulse: bool,
    timing: CircuitTiming = CircuitTiming(),
    voltage_col: str = "v(n3)",
    pulse_count_threshold: float = 0.95,
    polarity: str = "abs",
) -> dict[str, Any]:
    """Backward-compatible wrapper using the stage-resolved classifier."""
    return classify_dcsfq_stage_operation(df, expected_pulse=expected_pulse, timing=timing, event_threshold=pulse_count_threshold)


def simulate_logic_case(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    iin_a: float,
    input_threshold_a: Optional[float] = None,
    bias_scale: float = 1.0,
    expected_pulse: Optional[bool] = None,
    timing: CircuitTiming = CircuitTiming(),
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    work_dir: Optional[str | os.PathLike[str]] = None,
    voltage_col: str = "v(jtl2)",
    pulse_count_threshold: float = 0.95,
    polarity: str = "abs",
    return_waveform: bool = False,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Render, run, and classify one input/bias/process case."""
    threshold = design.input_threshold_a(process) if input_threshold_a is None else float(input_threshold_a)
    if expected_pulse is None:
        expected_pulse = float(iin_a) >= threshold
    netlist = render_dcsfq_netlist(
        design,
        process=process,
        iin_a=float(iin_a),
        bias_scale=float(bias_scale),
        timing=timing,
        sample=sample,
        variation=variation,
    )
    try:
        df = run_wrspice_netlist(
            netlist,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            work_dir=work_dir,
        )
        result = classify_dcsfq_stage_operation(
            df,
            expected_pulse=bool(expected_pulse),
            timing=timing,
        )
        drv = drive_resistor_values(design, process=process, timing=timing, sample=sample, variation=variation)
        result.update(pulse_work_metrics(
            df,
            timing=timing,
            design=design,
            process=process,
            sample=sample,
            variation=variation,
            **drv,
        ))
    except Exception as exc:
        if fail_on_error:
            raise
        result = {
            "pass": False,
            "expected_pulse": bool(expected_pulse),
            "produced_pulse": False,
            "pulse_count_phi0": np.nan,
            "error": repr(exc),
        }
        df = None
    result.update(
        {
            "design_id": design.design_id,
            "iin_a": float(iin_a),
            "input_threshold_a": threshold,
            "bias_scale": float(bias_scale),
            "jc_scale": float(sample.jc_scale),
            "j1_jc_local": float(sample.j1_jc_local),
            "j2_jc_local": float(sample.j2_jc_local),
            "j3_jc_local": float(sample.j3_jc_local),
            "jtl1_jc_local": float(sample.jtl1_jc_local),
            "jtl2_jc_local": float(sample.jtl2_jc_local),
            "l_scale": float(sample.l_scale),
            "ls_local": float(sample.ls_local),
            "l1_local": float(sample.l1_local),
            "l2_local": float(sample.l2_local),
            "iin_eta": float(iin_a) / max(design.ic_ref_a(process), 1e-30),
            "input_threshold_eta": threshold / max(design.ic_ref_a(process), 1e-30),
            "beta_c": float(process.beta_c),
            "omega": float(process.omega),
            "iin_actual_est_a": float(iin_a) / max(resistor_scale_for(process, sample, variation, role="input", resistor_name="rin"), 1e-30),
            "bias_actual_est_a": (design.nominal_bias_a(process) * float(bias_scale)) / max(resistor_scale_for(process, sample, variation, role="bias", resistor_name="rbias"), 1e-30),
            **resistor_variation_metadata(process, sample, variation),
        }
    )
    if return_waveform:
        result["waveform"] = df
        result["netlist"] = netlist
    return result


def _simulate_logic_case_star(kwargs: dict[str, Any]) -> dict[str, Any]:
    return simulate_logic_case(**kwargs)


def _run_case_jobs(jobs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    if not jobs:
        return []
    if workers == 1:
        return [_simulate_logic_case_star(job) for job in jobs]
    with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
        return list(ex.map(_simulate_logic_case_star, jobs))



def _resolve_input_current_grid(
    *,
    design: DCSFQDesign,
    process: ProcessModel,
    input_currents_a: Optional[Sequence[float]] = None,
    input_etas: Optional[Sequence[float]] = None,
) -> list[float]:
    if input_currents_a is not None:
        return [float(x) for x in input_currents_a]
    if input_etas is not None:
        ic_nom = design.ic_ref_a(process)
        return [float(x) * ic_nom for x in input_etas]
    raise ValueError("Provide input_currents_a or input_etas")


def _expected_pulse_for_point(
    *,
    mode: str,
    iin_a: float,
    design: DCSFQDesign,
    process: ProcessModel,
    bias_scale: float,
    input_spec: Optional[InputSpecLike],
    sample: ProcessSample,
    variation: Optional[VariationModel],
    input_guard: float,
) -> tuple[bool, Optional[InputTestSpec]]:
    if mode == "always":
        return True, None
    if mode == "never":
        return False, None
    if mode == "analytic_threshold":
        spec = resolve_input_spec(
            input_spec,
            design=design,
            process=process,
            bias_scale=float(bias_scale),
            sample=sample,
            variation=variation,
            input_guard=input_guard,
        )
        return bool(float(iin_a) >= float(spec.threshold_a)), spec
    raise ValueError("expected_pulse_mode must be 'always', 'never', or 'analytic_threshold'")


def evaluate_operating_point(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    iin_a: float,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    timing: CircuitTiming = CircuitTiming(),
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    fail_on_error: bool = False,
    return_waveform: bool = False,
) -> dict[str, Any]:
    """Run and classify one (bias, input, process-sample) operating point."""
    expected, spec = _expected_pulse_for_point(
        mode=expected_pulse_mode,
        iin_a=float(iin_a),
        design=design,
        process=process,
        bias_scale=float(bias_scale),
        input_spec=input_spec,
        sample=sample,
        variation=variation,
        input_guard=input_guard,
    )
    threshold_a = spec.threshold_a if spec is not None else np.nan
    res = simulate_logic_case(
        design,
        process=process,
        iin_a=float(iin_a),
        input_threshold_a=None if spec is None else spec.threshold_a,
        bias_scale=float(bias_scale),
        expected_pulse=expected,
        timing=timing,
        sample=sample,
        variation=variation,
        wrspice_command=wrspice_command,
        pywrspice_path=pywrspice_path,
        return_waveform=return_waveform,
        fail_on_error=fail_on_error,
    )
    if spec is not None:
        res["input_threshold_a"] = float(spec.threshold_a)
        res["input_threshold_eta"] = spec.threshold_eta
        res["eta_b_applied"] = spec.eta_b_applied
    else:
        res["input_threshold_a"] = threshold_a
    res["iin_eta"] = float(iin_a) / max(design.ic_ref_a(process), 1e-30)
    res["expected_pulse_mode"] = expected_pulse_mode
    return res


def _evaluate_operating_point_star(kwargs: dict[str, Any]) -> dict[str, Any]:
    return evaluate_operating_point(**kwargs)


def fixed_grid_operating_sweep(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Sequence[float],
    input_currents_a: Optional[Sequence[float]] = None,
    input_etas: Optional[Sequence[float]] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    workers: int = 1,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    rng: np.random.Generator | int | None = None,
    fail_on_error: bool = False,
    include_stage_areas: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fixed 2-D operating map over bias scale and input current.

    If variation and n_mc are supplied, each grid point is evaluated for all
    samples and summarized by pass probability.  The returned DataFrame is a
    point-level summary with enough flattened switching-count columns to debug
    the dominant failure modes; per-sample rows are returned in details.
    """
    currents = _resolve_input_current_grid(design=design, process=process, input_currents_a=input_currents_a, input_etas=input_etas)
    if variation is not None and int(n_mc) > 0:
        samples = draw_process_samples(int(n_mc), variation, rng=rng)
    else:
        variation = None
        samples = [ProcessSample()]

    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for bs in bias_scales:
        for ia in currents:
            for sid, sample in enumerate(samples):
                jobs.append(dict(
                    design=design,
                    process=process,
                    bias_scale=float(bs),
                    iin_a=float(ia),
                    input_spec=input_spec,
                    input_guard=input_guard,
                    expected_pulse_mode=expected_pulse_mode,
                    timing=timing,
                    sample=sample,
                    variation=variation,
                    wrspice_command=wrspice_command,
                    pywrspice_path=pywrspice_path,
                    fail_on_error=fail_on_error,
                    return_waveform=False,
                ))
                meta.append({"bias_scale": float(bs), "iin_a": float(ia), "sample_id": sid})

    if workers == 1:
        results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="fixed bias/input sweep", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="fixed bias/input sweep", enabled=show_progress))

    sample_rows: list[dict[str, Any]] = []
    for r, m in zip(results, meta):
        rr = dict(r)
        rr["sample_id"] = m["sample_id"]
        sample_rows.append(flatten_stage_result(rr, include_stage_areas=include_stage_areas))
    sample_df = pd.DataFrame(sample_rows)

    group_cols = ["bias_scale", "iin_a"]
    summary_rows: list[dict[str, Any]] = []
    for (bs, ia), g in sample_df.groupby(group_cols, dropna=False):
        pass_prob = float(g["pass"].astype(bool).mean()) if len(g) else np.nan
        exemplar = g.iloc[0].to_dict()
        row = {"bias_scale": float(bs), "iin_a": float(ia), "iin_eta": float(ia) / max(design.ic_ref_a(process), 1e-30), "n_samples": int(len(g)), "pass_probability": pass_prob, "pass": bool(pass_prob >= 0.5)}
        for key in ["input_threshold_a", "input_threshold_eta", "expected_pulse", "expected_pulse_mode"]:
            if key in exemplar:
                row[key] = exemplar[key]
        # Include most common failure mode and a representative failing row's counts.
        fails = g[~g["pass"].astype(bool)] if "pass" in g else pd.DataFrame()
        if len(fails):
            row["dominant_failure_reasons"] = str(fails["failure_reasons"].mode().iloc[0]) if "failure_reasons" in fails else ""
            rep = fails.iloc[0].to_dict()
        else:
            row["dominant_failure_reasons"] = ""
            rep = exemplar
        for k, v in rep.items():
            if k.endswith("_count") or k.endswith("_first_stage") or k.endswith("_first_stage_index") or "_count_" in k:
                row[f"representative_{k}"] = v
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values(["bias_scale", "iin_a"]).reset_index(drop=True)
    return summary_df, {"sample_df": sample_df, "raw_results": results, "samples": samples}


def _eval_operating_probability(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    iin_a: float,
    input_spec: Optional[InputSpecLike],
    input_guard: float,
    expected_pulse_mode: str,
    variation: Optional[VariationModel],
    samples: Sequence[ProcessSample],
    timing: CircuitTiming,
    wrspice_command: str,
    pywrspice_path: Optional[str | os.PathLike[str]],
    fail_on_error: bool,
    workers: int = 1,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Evaluate pass probability at one operating point.

    With process variation, each ProcessSample is a separate WRSpice run.
    ``workers`` parallelizes those per-sample runs for adaptive maps, where
    point evaluations are otherwise sequential by design.
    """
    jobs: list[dict[str, Any]] = []
    for sample in samples:
        jobs.append(dict(
            design=design,
            process=process,
            bias_scale=float(bias_scale),
            iin_a=float(iin_a),
            input_spec=input_spec,
            input_guard=input_guard,
            expected_pulse_mode=expected_pulse_mode,
            timing=timing,
            sample=sample,
            variation=variation,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            fail_on_error=fail_on_error,
        ))
    if int(workers) == 1 or len(jobs) <= 1:
        raw_results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="MC samples", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            raw_results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="MC samples", enabled=show_progress))

    rows = []
    for sid, r in enumerate(raw_results):
        rr = dict(r)
        rr["sample_id"] = sid
        rows.append(flatten_stage_result(rr))
    df = pd.DataFrame(rows)
    prob = float(df["pass"].astype(bool).mean()) if len(df) else np.nan
    return {"bias_scale": float(bias_scale), "iin_a": float(iin_a), "iin_eta": float(iin_a) / max(design.ic_ref_a(process), 1e-30), "value": prob, "pass_probability": prob, "pass": bool(prob >= 0.5), "sample_df": df}

def _scale_2d_points_for_delaunay(
    points: np.ndarray,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale 2-D physical coordinates into approximately unit coordinates."""
    pts = np.asarray(points, dtype=float)
    offsets = np.array([float(x_range[0]), float(y_range[0])], dtype=float)
    spans = np.array([float(x_range[1]) - float(x_range[0]), float(y_range[1]) - float(y_range[0])], dtype=float)
    spans = np.where(np.abs(spans) < 1e-300, 1.0, spans)
    scaled = (pts - offsets) / spans
    return scaled, spans, offsets


def _unscale_2d_points_from_delaunay(
    points_scaled: np.ndarray,
    *,
    spans: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    return np.asarray(points_scaled, dtype=float) * spans + offsets


def _probability_edge_needs_refinement(
    v0: float,
    v1: float,
    *,
    probability_gray_zone: tuple[float, float],
    min_probability_jump: float = 0.10,
    pass_threshold: float = 0.5,
) -> bool:
    """Return true when an edge is informative for pass/probability boundary refinement."""
    if not (np.isfinite(v0) and np.isfinite(v1)):
        return False
    lo = float(min(v0, v1))
    hi = float(max(v0, v1))
    gray_lo, gray_hi = map(float, probability_gray_zone)
    crosses_pass = lo < float(pass_threshold) <= hi
    touches_gray = (lo <= gray_hi) and (hi >= gray_lo)
    endpoint_in_gray = (gray_lo <= float(v0) <= gray_hi) or (gray_lo <= float(v1) <= gray_hi)
    steep = abs(float(v1) - float(v0)) >= float(min_probability_jump)
    # Binary deterministic maps refine pass/fail edges.  Monte-Carlo maps also
    # refine probability gray zones and sufficiently steep probability changes.
    return bool(crosses_pass or endpoint_in_gray or (touches_gray and steep))


def propose_delaunay_edge_midpoints(
    points: np.ndarray,
    values: np.ndarray,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    probability_gray_zone: tuple[float, float] = (0.05, 0.95),
    min_probability_jump: float = 0.10,
    pass_threshold: float = 0.5,
    min_dx: float = 2e-3,
    min_dy: float = 2e-3,
    max_new_points: Optional[int] = None,
) -> np.ndarray:
    """Propose new adaptive points using Delaunay edge midpoints.

    This mirrors the key geometric idea in Adapt.refine_scalar_field: build a
    Delaunay mesh in scaled coordinates, evaluate finite differences along
    simplex edges, and insert points at

        mesh.points[simplex_vertex] + 0.5 * cdiff(mesh.points[simplex])

    for edges whose scalar field changes enough to matter.  Because the mesh is
    recomputed after each iteration, new points are not constrained to the
    original rectangular grid; they follow the evolving geometry of the observed
    pass/probability field.
    """
    pts = np.asarray(points, dtype=float)
    vals = np.asarray(values, dtype=float).reshape(-1)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if len(pts) != len(vals):
        raise ValueError("points and values must have matching lengths")
    if len(pts) < 3:
        return np.empty((0, 2), dtype=float)
    if Delaunay is None:
        raise RuntimeError("scipy.spatial.Delaunay is required for adaptive 2-D refinement")

    scaled, spans, offsets = _scale_2d_points_for_delaunay(pts, x_range=x_range, y_range=y_range)
    try:
        mesh = Delaunay(scaled)
    except QhullError:
        return np.empty((0, 2), dtype=float)

    proposals_scaled: list[np.ndarray] = []
    priorities: list[float] = []
    seen_edges: set[tuple[int, int]] = set()
    for simplex in mesh.simplices:
        # Same cyclic-edge pattern as Adapt.cdiff(mesh.points[simp]).
        for local_i, vi in enumerate(simplex):
            vj = simplex[(local_i + 1) % len(simplex)]
            edge_key = tuple(sorted((int(vi), int(vj))))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            p0 = pts[int(vi)]
            p1 = pts[int(vj)]
            if (abs(p1[0] - p0[0]) <= float(min_dx)) and (abs(p1[1] - p0[1]) <= float(min_dy)):
                continue
            f0 = vals[int(vi)]
            f1 = vals[int(vj)]
            if _probability_edge_needs_refinement(
                float(f0),
                float(f1),
                probability_gray_zone=probability_gray_zone,
                min_probability_jump=min_probability_jump,
                pass_threshold=pass_threshold,
            ):
                # midpoint in scaled coordinates, explicitly matching the
                # half_delta_r construction in Adapt.refine_scalar_field.
                ps0 = scaled[int(vi)]
                ps1 = scaled[int(vj)]
                proposals_scaled.append(ps0 + 0.5 * (ps1 - ps0))
                priorities.append(abs(float(f1) - float(f0)))

    if not proposals_scaled:
        return np.empty((0, 2), dtype=float)
    arr_scaled = np.vstack(proposals_scaled)
    arr = _unscale_2d_points_from_delaunay(arr_scaled, spans=spans, offsets=offsets)

    # Bound, dedupe, and prioritize largest scalar-field jumps first.
    arr[:, 0] = np.clip(arr[:, 0], float(x_range[0]), float(x_range[1]))
    arr[:, 1] = np.clip(arr[:, 1], float(y_range[0]), float(y_range[1]))
    pri = np.asarray(priorities, dtype=float)
    order = np.argsort(-pri)
    rounded_seen: set[tuple[float, float]] = set()
    unique: list[np.ndarray] = []
    for idx in order:
        key = (round(float(arr[idx, 0]), 14), round(float(arr[idx, 1]), 20))
        if key in rounded_seen:
            continue
        rounded_seen.add(key)
        unique.append(arr[idx])
        if max_new_points is not None and len(unique) >= int(max_new_points):
            break
    return np.vstack(unique) if unique else np.empty((0, 2), dtype=float)


def adaptive_operating_sweep_2d(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_range: tuple[float, float],
    input_eta_range: Optional[tuple[float, float]] = None,
    input_current_range_a: Optional[tuple[float, float]] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    coarse_shape: tuple[int, int] = (5, 5),
    max_iters: int = 4,
    max_points: int = 200,
    min_bias_step: float = 2e-3,
    min_input_step_eta: float = 2e-3,
    probability_gray_zone: tuple[float, float] = (0.05, 0.95),
    min_probability_jump: float = 0.10,
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    workers: int = 1,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    rng: np.random.Generator | int | None = None,
    fail_on_error: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Adaptive 2-D operating map over bias scale and input current.

    Version 11 uses Delaunay edge-midpoint refinement rather than rectangular
    quadtree refinement.  The algorithm starts from a coarse rectangular seed
    grid, but each subsequent iteration triangulates all evaluated points and
    adds midpoints along Delaunay simplex edges where the pass/probability field
    crosses the logical boundary or enters the probability gray zone.  This is
    the same geometric mechanism used by Adapt.refine_scalar_field and prevents
    new points from remaining locked to the original rectangular cell edges.

    With no process variation, each point is binary and refinement follows the
    0/1 pass boundary.  With process variation, each point is a Monte-Carlo pass
    probability and refinement follows gray-zone/probability-gradient features.
    """
    if input_current_range_a is None:
        if input_eta_range is None:
            raise ValueError("Provide input_eta_range or input_current_range_a")
        ic_nom = design.ic_ref_a(process)
        input_current_range_a = (float(input_eta_range[0]) * ic_nom, float(input_eta_range[1]) * ic_nom)
    else:
        input_current_range_a = (float(input_current_range_a[0]), float(input_current_range_a[1]))
    bias_range = (float(bias_range[0]), float(bias_range[1]))

    if variation is not None and int(n_mc) > 0:
        samples = draw_process_samples(int(n_mc), variation, rng=rng)
    else:
        variation = None
        samples = [ProcessSample()]

    evals: dict[tuple[float, float], dict[str, Any]] = {}

    def eval_pt(bs: float, ia: float) -> dict[str, Any]:
        key = (round(float(bs), 14), round(float(ia), 20))
        if key not in evals:
            evals[key] = _eval_operating_probability(
                design,
                process=process,
                bias_scale=float(bs),
                iin_a=float(ia),
                input_spec=input_spec,
                input_guard=input_guard,
                expected_pulse_mode=expected_pulse_mode,
                variation=variation,
                samples=samples,
                timing=timing,
                wrspice_command=wrspice_command,
                pywrspice_path=pywrspice_path,
                fail_on_error=fail_on_error,
                workers=workers,
                show_progress=False,
            )
        return evals[key]

    bx = np.linspace(bias_range[0], bias_range[1], int(coarse_shape[0]))
    iy = np.linspace(input_current_range_a[0], input_current_range_a[1], int(coarse_shape[1]))
    initial_pairs = [(float(bs), float(ia)) for bs in bx for ia in iy]
    for bs, ia in _iter_progress(initial_pairs, total=len(initial_pairs), desc="adaptive seed grid", enabled=show_progress):
        eval_pt(bs, ia)

    history: list[dict[str, Any]] = []
    ic_nom = design.ic_ref_a(process)
    min_input_step_a = float(min_input_step_eta) * ic_nom

    for it in range(int(max_iters)):
        point_rows_current = list(evals.values())
        points = np.array([[r["bias_scale"], r["iin_a"]] for r in point_rows_current], dtype=float)
        values = np.array([r["pass_probability"] for r in point_rows_current], dtype=float)
        remaining = int(max_points) - len(evals)
        if remaining <= 0:
            history.append({"iteration": it, "added": 0, "proposed": 0, "n_points": len(evals), "reason": "max_points"})
            break
        try:
            proposals = propose_delaunay_edge_midpoints(
                points,
                values,
                x_range=bias_range,
                y_range=input_current_range_a,
                probability_gray_zone=probability_gray_zone,
                min_probability_jump=min_probability_jump,
                pass_threshold=0.5,
                min_dx=float(min_bias_step),
                min_dy=float(min_input_step_a),
                max_new_points=remaining,
            )
        except RuntimeError:
            # Fall back to no refinement if scipy is unavailable; this keeps the
            # coarse grid result usable and makes the failure explicit.
            history.append({"iteration": it, "added": 0, "proposed": 0, "n_points": len(evals), "reason": "delaunay_unavailable"})
            break
        added = 0
        proposed = len(proposals)
        for bs, ia in _iter_progress(proposals, total=len(proposals), desc=f"adaptive iter {it}", enabled=show_progress):
            before = len(evals)
            eval_pt(float(bs), float(ia))
            added += max(0, len(evals) - before)
            if len(evals) >= int(max_points):
                break
        history.append({"iteration": it, "added": int(added), "proposed": int(proposed), "n_points": len(evals), "method": "delaunay_edge_midpoint"})
        if added == 0:
            break

    point_rows = []
    sample_rows: list[dict[str, Any]] = []
    for res in evals.values():
        point_rows.append({k: v for k, v in res.items() if k != "sample_df"})
        sdf = res.get("sample_df")
        if isinstance(sdf, pd.DataFrame) and len(sdf) > 0:
            # Avoid pd.concat on frames that may contain empty/all-NA columns.
            # Pandas 2.2+ emits a FutureWarning for that pattern, and future
            # dtype inference may change.  Building records directly preserves
            # all diagnostic columns while producing stable dtypes and avoids
            # the misleading impression that an adaptive point was not filled.
            for rec in sdf.to_dict(orient="records"):
                row = dict(rec)
                row.setdefault("bias_scale", res["bias_scale"])
                row.setdefault("iin_a", res["iin_a"])
                row.setdefault("iin_eta", res["iin_eta"])
                sample_rows.append(row)
    point_df = pd.DataFrame(point_rows).sort_values(["bias_scale", "iin_a"]).reset_index(drop=True)
    sample_df = pd.DataFrame(sample_rows) if sample_rows else pd.DataFrame()
    return point_df, {
        "sample_df": sample_df,
        "history": history,
        "samples": samples,
        "evaluations": evals,
        "adaptive_method": "delaunay_edge_midpoint",
        "probability_gray_zone": probability_gray_zone,
        "min_probability_jump": float(min_probability_jump),
    }


def sweep_dynamic_parameters(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    beta_c_values: Sequence[float],
    omega_values: Sequence[float],
    bias_scale: float,
    input_current_a: Optional[float] = None,
    input_eta: Optional[float] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    fail_on_error: bool = False,
    include_stage_areas: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sweep DCSFQ beta_c and Omega at a fixed design and operating point.

    The generated netlists keep JTL receiver junctions at beta_c=1 regardless
    of the swept DCSFQ beta_c value.
    """
    if input_current_a is None:
        if input_eta is None:
            # Use the bias-dependent analytic threshold plus guard if neither is supplied.
            spec = resolve_input_spec(input_spec, design=design, process=process, bias_scale=float(bias_scale), input_guard=input_guard)
            input_current_a = spec.high_iin_a
        else:
            input_current_a = float(input_eta) * design.ic_ref_a(process)
    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for beta in beta_c_values:
        for omega in omega_values:
            p = replace(process, beta_c=float(beta), omega=float(omega))
            jobs.append(dict(
                design=design,
                process=p,
                bias_scale=float(bias_scale),
                iin_a=float(input_current_a),
                input_spec=input_spec,
                input_guard=input_guard,
                expected_pulse_mode=expected_pulse_mode,
                timing=timing,
                wrspice_command=wrspice_command,
                pywrspice_path=pywrspice_path,
                fail_on_error=fail_on_error,
            ))
            meta.append({"beta_c": float(beta), "omega": float(omega)})
    if workers == 1:
        results = [evaluate_operating_point(**job) for job in jobs]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_evaluate_operating_point_star, jobs))
    rows = []
    for r, m in zip(results, meta):
        rr = dict(r)
        rr.update(m)
        rows.append(flatten_stage_result(rr, include_stage_areas=include_stage_areas))
    df = pd.DataFrame(rows).sort_values(["beta_c", "omega"]).reset_index(drop=True)
    return df, {"raw_results": results}



# -----------------------------------------------------------------------------
# Measured input-threshold helpers
# -----------------------------------------------------------------------------


def measure_input_threshold_at_bias(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    search_scale: tuple[float, float] = (0.50, 2.00),
    coarse_points: int = 9,
    refine_iters: int = 8,
    timing: CircuitTiming = CircuitTiming(),
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Measure the minimum input current giving correct edge switching.

    The analytic bias-dependent threshold seeds the search interval.  The
    returned threshold is the lowest tested/refined input current for which J1
    and J2 switch once on both input edges and the output-stage detector passes.
    """
    spec = resolve_input_spec(
        input_spec,
        design=design,
        process=process,
        bias_scale=float(bias_scale),
        sample=sample,
        variation=variation,
        input_guard=input_guard,
    )
    center = max(abs(spec.threshold_a), 1e-15)
    lo = float(search_scale[0]) * center
    hi = float(search_scale[1]) * center
    xs = list(np.linspace(lo, hi, int(coarse_points)))
    evals: list[dict[str, Any]] = []

    def run_amp(x: float) -> dict[str, Any]:
        r = simulate_logic_case(
            design,
            process=process,
            iin_a=float(x),
            input_threshold_a=spec.threshold_a,
            bias_scale=float(bias_scale),
            expected_pulse=True,
            timing=timing,
            sample=sample,
            variation=variation,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            fail_on_error=fail_on_error,
        )
        r["iin_a"] = float(x)
        return r

    for x in xs:
        evals.append(run_amp(float(x)))

    evals_sorted = sorted(evals, key=lambda r: r["iin_a"])
    passing = [r for r in evals_sorted if bool(r.get("pass", False))]
    if not passing:
        return {
            "bias_scale": float(bias_scale),
            "threshold_a": np.nan,
            "threshold_eta": np.nan,
            "analytic_threshold_a": spec.threshold_a,
            "pass_found": False,
            "evaluations": pd.DataFrame(evals_sorted),
        }

    first_pass = passing[0]
    pass_idx = evals_sorted.index(first_pass)
    if pass_idx == 0:
        low_x, high_x = lo, first_pass["iin_a"]
    else:
        low_x, high_x = evals_sorted[pass_idx - 1]["iin_a"], first_pass["iin_a"]

    for _ in range(int(refine_iters)):
        mid = 0.5 * (low_x + high_x)
        r = run_amp(mid)
        evals_sorted.append(r)
        if bool(r.get("pass", False)):
            high_x = mid
        else:
            low_x = mid

    ic_ref = effective_normalized_design_parameters(
        design,
        process=process,
        bias_scale=bias_scale,
        sample=sample,
        variation=variation,
        use_sampled_parameters=True,
    )["ic_ref_a"]
    return {
        "bias_scale": float(bias_scale),
        "threshold_a": float(high_x),
        "threshold_eta": float(high_x / ic_ref),
        "analytic_threshold_a": spec.threshold_a,
        "analytic_threshold_eta": spec.threshold_eta,
        "pass_found": True,
        "evaluations": pd.DataFrame(sorted(evals_sorted, key=lambda r: r["iin_a"])),
    }


def measure_input_thresholds_for_biases(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Sequence[float],
    **kwargs: Any,
) -> tuple[pd.DataFrame, dict[float, dict[str, Any]]]:
    """Measure input thresholds for a list of bias scales."""
    details: dict[float, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for bs in bias_scales:
        res = measure_input_threshold_at_bias(design, process=process, bias_scale=float(bs), **kwargs)
        details[float(bs)] = res
        rows.append({k: v for k, v in res.items() if k != "evaluations"})
    return pd.DataFrame(rows), details


# -----------------------------------------------------------------------------
# Per-bias functionality and yield evaluators
# -----------------------------------------------------------------------------


def nominal_functionality_at_bias(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    require_low_and_high: bool = True,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Return binary functionality at one bias scale for the nominal process.

    In v4, input_spec is resolved at this bias point.  If input_spec is None,
    the default is the phi_J1=pi/2 analytic threshold function.
    """
    spec = resolve_input_spec(
        input_spec,
        design=design,
        process=process,
        bias_scale=float(bias_scale),
        sample=ProcessSample(),
        variation=None,
        input_guard=input_guard,
    )
    cases = [(spec.high_iin_a, True)]
    if require_low_and_high:
        cases.insert(0, (spec.low_iin_a, False))
    jobs = [
        dict(
            design=design,
            process=process,
            iin_a=float(iin),
            input_threshold_a=spec.threshold_a,
            bias_scale=float(bias_scale),
            expected_pulse=expected,
            timing=timing,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            fail_on_error=fail_on_error,
        )
        for iin, expected in cases
    ]
    case_results = _run_case_jobs(jobs, workers)
    ok = bool(all(r.get("pass", False) for r in case_results))
    return {
        "bias_scale": float(bias_scale),
        "value": float(ok),
        "pass": ok,
        "input_spec": spec,
        "input_threshold_a": spec.threshold_a,
        "input_threshold_eta": spec.threshold_eta,
        "input_low_a": spec.low_iin_a,
        "input_high_a": spec.high_iin_a,
        "eta_b_applied": spec.eta_b_applied,
        "cases": case_results,
    }


def yield_probability_at_bias(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    input_spec: Optional[InputSpecLike] = None,
    samples: Sequence[ProcessSample],
    variation: VariationModel,
    input_guard: float = 0.10,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    require_low_and_high: bool = True,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Return Monte-Carlo success probability at one bias scale.

    For callable input_spec, the input threshold is resolved separately for each
    process sample.  This preserves the same analytic normalization used by the
    perturbed WRSpice deck.  Pass a fixed InputTestSpec if the desired yield
    experiment is instead against fixed physical input amplitudes.
    """
    jobs: list[dict[str, Any]] = []
    sample_ids: list[int] = []
    specs: list[InputTestSpec] = []
    for sample_id, sample in enumerate(samples):
        spec = resolve_input_spec(
            input_spec,
            design=design,
            process=process,
            bias_scale=float(bias_scale),
            sample=sample,
            variation=variation,
            input_guard=input_guard,
        )
        specs.append(spec)
        cases = [(spec.high_iin_a, True)]
        if require_low_and_high:
            cases.insert(0, (spec.low_iin_a, False))
        for iin, expected in cases:
            sample_ids.append(sample_id)
            jobs.append(
                dict(
                    design=design,
                    process=process,
                    iin_a=float(iin),
                    input_threshold_a=spec.threshold_a,
                    bias_scale=float(bias_scale),
                    expected_pulse=expected,
                    timing=timing,
                    sample=sample,
                    variation=variation,
                    wrspice_command=wrspice_command,
                    pywrspice_path=pywrspice_path,
                    fail_on_error=fail_on_error,
                )
            )
    case_results = _run_case_jobs(jobs, workers)
    cases_df = pd.DataFrame(case_results)
    if len(cases_df):
        cases_df.insert(0, "sample_id", sample_ids)
        per_sample = cases_df.groupby("sample_id")["pass"].all().reset_index(name="pass")
        prob = float(per_sample["pass"].mean())
    else:
        per_sample = pd.DataFrame(columns=["sample_id", "pass"])
        prob = np.nan

    spec_df = pd.DataFrame([asdict(s) for s in specs]) if specs else pd.DataFrame()
    return {
        "bias_scale": float(bias_scale),
        "value": prob,
        "yield": prob,
        "per_sample": per_sample,
        "input_specs": spec_df,
        "input_threshold_a_mean": float(spec_df["threshold_a"].mean()) if len(spec_df) else np.nan,
        "input_threshold_a_std": float(spec_df["threshold_a"].std(ddof=0)) if len(spec_df) else np.nan,
        "cases": cases_df,
    }


# -----------------------------------------------------------------------------
# Adaptive 1-D sweep
# -----------------------------------------------------------------------------


def _unique_sorted(xs: Iterable[float], *, ndigits: int = 14) -> np.ndarray:
    seen: dict[float, float] = {}
    for x in xs:
        xr = round(float(x), ndigits)
        seen[xr] = float(x)
    return np.array(sorted(seen.values()), dtype=float)


def initial_bias_grid_from_design(design: DCSFQDesign, config: AdaptiveSweepConfig) -> np.ndarray:
    if design.analytic_bias_scale_min is None or design.analytic_bias_scale_max is None:
        raise ValueError("Design does not contain analytic bias-scale limits.")
    lo = float(design.analytic_bias_scale_min)
    hi = float(design.analytic_bias_scale_max)
    if hi <= lo:
        raise ValueError(f"Invalid analytic bias-scale range: {lo} .. {hi}")
    n = max(2, int(config.coarse_points))
    xs = np.linspace(lo, hi, n)
    if config.include_endpoints:
        xs = np.concatenate(([lo], xs, [hi]))
    if design.analytic_bias_scale_center is not None:
        xs = np.concatenate((xs, [float(design.analytic_bias_scale_center)]))
    return _unique_sorted(xs)


def _new_points_for_iteration(
    points: np.ndarray,
    values: np.ndarray,
    *,
    mode: str,
    config: AdaptiveSweepConfig,
) -> list[float]:
    order = np.argsort(points)
    xs = np.asarray(points, dtype=float)[order]
    ys = np.asarray(values, dtype=float)[order]
    new: list[float] = []

    gray_low, gray_high = config.probability_gray_zone
    pass_thr = config.binary_pass_threshold

    for x0, x1, y0, y1 in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        dx = float(x1 - x0)
        if dx <= config.min_dx:
            continue
        if not np.isfinite(y0) or not np.isfinite(y1):
            new.append(0.5 * (x0 + x1))
            continue

        refine = False
        if mode == "binary":
            b0 = y0 >= pass_thr
            b1 = y1 >= pass_thr
            refine = (b0 != b1)
        elif mode == "probability":
            lo = min(y0, y1)
            hi = max(y0, y1)
            endpoint_in_gray = (gray_low < y0 < gray_high) or (gray_low < y1 < gray_high)
            interval_crosses_gray = (lo <= gray_low <= hi) or (lo <= gray_high <= hi)
            interval_crosses_target = lo <= config.target_yield <= hi
            steep = abs(y1 - y0) >= config.min_probability_jump
            refine = endpoint_in_gray or interval_crosses_gray or interval_crosses_target or (steep and hi >= gray_low and lo <= gray_high)
        else:
            raise ValueError("mode must be 'binary' or 'probability'")

        if refine:
            new.append(0.5 * (x0 + x1))

    return new


def adaptive_1d_sweep(
    evaluator: Callable[[float], dict[str, Any]],
    initial_points: Sequence[float],
    *,
    mode: str,
    config: AdaptiveSweepConfig = AdaptiveSweepConfig(),
) -> dict[str, Any]:
    """Generic 1-D adaptive sweep.

    evaluator(x) must return a dict with at least {'value': scalar}.  For
    binary margins, value is 0/1.  For yield sweeps, value is probability.
    """
    points = _unique_sorted(initial_points)
    evaluations: dict[float, dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    def eval_new(xs: Sequence[float]) -> None:
        for x in xs:
            xr = float(x)
            if any(abs(xr - old) <= 1e-14 for old in evaluations):
                continue
            evaluations[xr] = evaluator(xr)

    eval_new(points)

    for iteration in range(int(config.max_iters)):
        points = _unique_sorted(evaluations.keys())
        values = np.array([float(evaluations[float(x)]["value"]) for x in points], dtype=float)
        proposed = _new_points_for_iteration(points, values, mode=mode, config=config)
        proposed = [x for x in _unique_sorted(proposed) if all(abs(x - p) > 1e-14 for p in points)]

        remaining = int(config.max_points) - len(points)
        if remaining <= 0:
            history.append({"iteration": iteration, "added": 0, "reason": "max_points"})
            break
        if not proposed:
            history.append({"iteration": iteration, "added": 0, "reason": "converged"})
            break
        proposed = proposed[:remaining]
        eval_new(proposed)
        history.append({"iteration": iteration, "added": len(proposed), "reason": "refined"})

    points = _unique_sorted(evaluations.keys())
    values = np.array([float(evaluations[float(x)]["value"]) for x in points], dtype=float)
    return {
        "points": points,
        "values": values,
        "evaluations": evaluations,
        "history": history,
        "mode": mode,
        "config": asdict(config),
    }


def estimate_interval_above_threshold(
    points: Sequence[float],
    values: Sequence[float],
    *,
    threshold: float,
) -> dict[str, float]:
    """Estimate the widest contiguous interval where values >= threshold."""
    xs = np.asarray(points, dtype=float)
    ys = np.asarray(values, dtype=float)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    good = ys >= float(threshold)
    if not np.any(good):
        return {"low": np.nan, "high": np.nan, "center": np.nan, "width": 0.0}

    segments: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, g in enumerate(good):
        if g and start is None:
            start = i
        if start is not None and ((not g) or i == len(good) - 1):
            end = i - 1 if not g else i
            segments.append((start, end))
            start = None

    def edge_low(i0: int) -> float:
        if i0 == 0:
            return float(xs[i0])
        return float(0.5 * (xs[i0 - 1] + xs[i0]))

    def edge_high(i1: int) -> float:
        if i1 == len(xs) - 1:
            return float(xs[i1])
        return float(0.5 * (xs[i1] + xs[i1 + 1]))

    intervals = [(edge_low(i0), edge_high(i1), i0, i1) for i0, i1 in segments]
    low, high, _, _ = max(intervals, key=lambda t: t[1] - t[0])
    return {"low": low, "high": high, "center": 0.5 * (low + high), "width": max(0.0, high - low)}


# -----------------------------------------------------------------------------
# High-level SPICE analyses
# -----------------------------------------------------------------------------


def adaptive_bias_margin_for_design(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    config: AdaptiveSweepConfig = AdaptiveSweepConfig(),
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    require_low_and_high: bool = True,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Adaptive binary SPICE margin sweep for one nominal design."""
    initial = initial_bias_grid_from_design(design, config)

    def evaluator(bs: float) -> dict[str, Any]:
        return nominal_functionality_at_bias(
            design,
            process=process,
            bias_scale=bs,
            input_spec=input_spec,
            input_guard=input_guard,
            timing=timing,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            workers=workers,
            require_low_and_high=require_low_and_high,
            fail_on_error=fail_on_error,
        )

    sweep = adaptive_1d_sweep(evaluator, initial, mode="binary", config=config)
    interval = estimate_interval_above_threshold(
        sweep["points"], sweep["values"], threshold=config.binary_pass_threshold
    )
    return {
        "design_id": design.design_id,
        "margin_low": interval["low"],
        "margin_high": interval["high"],
        "margin_center": interval["center"],
        "margin_width": interval["width"],
        "adaptive_sweep": sweep,
        "per_bias": pd.DataFrame({"bias_scale": sweep["points"], "pass": sweep["values"] >= 0.5, "value": sweep["values"]}),
    }


def adaptive_yield_for_design(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    variation: VariationModel,
    n_mc: int,
    config: AdaptiveSweepConfig = AdaptiveSweepConfig(),
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    rng: np.random.Generator | int | None = None,
    require_low_and_high: bool = True,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Adaptive Monte-Carlo yield sweep for one design.

    The same Monte-Carlo samples are reused at all bias points to reduce noise in
    the estimated probability boundary.
    """
    samples = draw_process_samples(int(n_mc), variation, rng=rng)
    initial = initial_bias_grid_from_design(design, config)

    def evaluator(bs: float) -> dict[str, Any]:
        return yield_probability_at_bias(
            design,
            process=process,
            bias_scale=bs,
            input_spec=input_spec,
            input_guard=input_guard,
            samples=samples,
            variation=variation,
            timing=timing,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            workers=workers,
            require_low_and_high=require_low_and_high,
            fail_on_error=fail_on_error,
        )

    sweep = adaptive_1d_sweep(evaluator, initial, mode="probability", config=config)
    interval = estimate_interval_above_threshold(
        sweep["points"], sweep["values"], threshold=config.target_yield
    )
    imax = int(np.nanargmax(sweep["values"])) if len(sweep["values"]) else 0
    return {
        "design_id": design.design_id,
        "target_yield": config.target_yield,
        "yield_margin_low": interval["low"],
        "yield_margin_high": interval["high"],
        "yield_margin_center": interval["center"],
        "yield_margin_width": interval["width"],
        "max_yield": float(sweep["values"][imax]) if len(sweep["values"]) else np.nan,
        "max_yield_bias_scale": float(sweep["points"][imax]) if len(sweep["points"]) else np.nan,
        "adaptive_sweep": sweep,
        "per_bias": pd.DataFrame({"bias_scale": sweep["points"], "yield": sweep["values"]}),
    }


def analyze_margin_df_in_wrspice(
    margin_df: pd.DataFrame,
    *,
    process: ProcessModel,
    j1_area_um2: Optional[float] = None,
    j1_diameter_um: Optional[float] = None,
    j3_area_scale: Optional[float] = None,
    margin_config: AdaptiveSweepConfig = AdaptiveSweepConfig(),
    yield_config: Optional[AdaptiveSweepConfig] = None,
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    input_guard: float = 0.10,
    input_spec: Optional[InputSpecLike] = None,
    use_sampled_threshold_for_yield: bool = True,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    workers: int = 1,
    max_designs: Optional[int] = None,
    rng: np.random.Generator | int | None = None,
    only_passing: bool = True,
    pass_column: Optional[str] = None,
    allow_fallback_bias_range: bool = False,
    fallback_bias_scale_span: tuple[float, float] = (0.7, 1.3),
    require_low_and_high: bool = True,
    fail_on_error: bool = False,
) -> tuple[pd.DataFrame, dict[Any, dict[str, Any]]]:
    """Run adaptive SPICE margin and optional yield analysis for margin_df.

    Returns:
        summary_df, details_by_design_id
    """
    designs = margin_df_to_designs(
        margin_df,
        j1_area_um2=j1_area_um2,
        j1_diameter_um=j1_diameter_um,
        j3_area_scale=j3_area_scale,
        only_passing=only_passing,
        pass_column=pass_column,
        allow_fallback_bias_range=allow_fallback_bias_range,
        fallback_bias_scale_span=fallback_bias_scale_span,
    )
    if max_designs is not None:
        designs = designs[: int(max_designs)]

    if yield_config is None:
        yield_config = margin_config

    # Default v3 behavior: recompute eta_i_c at each bias point from the
    # phi_J1 = pi/2 critical condition.  In yield mode, the callable also
    # recomputes the normalized threshold for each process sample by default.
    if input_spec is None:
        input_spec = critical_condition_input_spec_factory(
            input_guard=input_guard,
            use_sampled_parameters=use_sampled_threshold_for_yield,
        )

    summaries: list[dict[str, Any]] = []
    details: dict[Any, dict[str, Any]] = {}

    for design in designs:
        row_like = margin_df.iloc[design.source_row_index].to_dict() if design.source_row_index is not None else {}
        design_input_spec = input_spec

        margin = adaptive_bias_margin_for_design(
            design,
            process=process,
            input_spec=design_input_spec,
            input_guard=input_guard,
            config=margin_config,
            timing=timing,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            workers=workers,
            require_low_and_high=require_low_and_high,
            fail_on_error=fail_on_error,
        )

        yres = None
        if variation is not None and int(n_mc) > 0:
            yres = adaptive_yield_for_design(
                design,
                process=process,
                input_spec=design_input_spec,
                input_guard=input_guard,
                variation=variation,
                n_mc=int(n_mc),
                config=yield_config,
                timing=timing,
                wrspice_command=wrspice_command,
                pywrspice_path=pywrspice_path,
                workers=workers,
                rng=rng,
                require_low_and_high=require_low_and_high,
                fail_on_error=fail_on_error,
            )

        center_bias_scale = design.analytic_bias_scale_center or 1.0
        try:
            center_spec = resolve_input_spec(
                design_input_spec,
                design=design,
                process=process,
                bias_scale=center_bias_scale,
                sample=ProcessSample(),
                variation=None,
                input_guard=input_guard,
            )
        except Exception:
            center_spec = input_test_spec_from_margin_row(row_like, design, process, input_guard=input_guard)

        lvals = design.l_values_h(process)
        row = {
            "design_id": design.design_id,
            "source_row_index": design.source_row_index,
            "alpha": design.alpha,
            "ell_s": design.ell_s,
            "ell_1": design.ell_1,
            "ell_2": design.ell_2,
            "eta_b": design.eta_b,
            "eta_i_threshold": design.eta_i_threshold,
            "analytic_bias_scale_min": design.analytic_bias_scale_min,
            "analytic_bias_scale_max": design.analytic_bias_scale_max,
            "j1_diameter_um": design.j1_diameter_um,
            "j2_diameter_um": diameter_from_junction_area_um2(design.j2_area_um2),
            "j3_diameter_um": diameter_from_junction_area_um2(design.j3_area_um2),
            "j2_area_scale": design.j2_area_scale,
            "j3_area_scale": design.j3_area_scale,
            "ic_ref_uA": design.ic_ref_a(process) * 1e6,
            "input_threshold_uA": center_spec.threshold_a * 1e6,
            "input_low_uA": center_spec.low_iin_a * 1e6,
            "input_high_uA": center_spec.high_iin_a * 1e6,
            "input_threshold_eta": center_spec.threshold_eta,
            "input_spec_source": center_spec.source,
            "nominal_bias_uA": design.nominal_bias_a(process) * 1e6,
            "ls_pH": lvals["ls_h"] * 1e12,
            "l1_pH": lvals["l1_h"] * 1e12,
            "l2_pH": lvals["l2_h"] * 1e12,
            "spice_margin_low": margin["margin_low"],
            "spice_margin_high": margin["margin_high"],
            "spice_margin_center": margin["margin_center"],
            "spice_margin_width": margin["margin_width"],
            "spice_margin_points": len(margin["adaptive_sweep"]["points"]),
        }
        if yres is not None:
            row.update(
                {
                    "spice_target_yield": yres["target_yield"],
                    "spice_yield_margin_low": yres["yield_margin_low"],
                    "spice_yield_margin_high": yres["yield_margin_high"],
                    "spice_yield_margin_center": yres["yield_margin_center"],
                    "spice_yield_margin_width": yres["yield_margin_width"],
                    "spice_max_yield": yres["max_yield"],
                    "spice_max_yield_bias_scale": yres["max_yield_bias_scale"],
                    "spice_yield_points": len(yres["adaptive_sweep"]["points"]),
                }
            )
        summaries.append(row)
        details[design.design_id] = {
            "design": design,
            "input_spec": design_input_spec,
            "margin": margin,
            "yield": yres,
        }

    return pd.DataFrame(summaries), details


# Backward-compatible high-level alias, but its first argument is now interpreted
# as a margin_df carrying analytic threshold and bias-range information.
analyze_sweep_df_in_wrspice = analyze_margin_df_in_wrspice


def render_preview_from_margin_df(
    margin_df: pd.DataFrame,
    *,
    process: ProcessModel,
    j1_area_um2: Optional[float] = None,
    j1_diameter_um: Optional[float] = None,
    j3_area_scale: Optional[float] = None,
    row_number: int = 0,
    input_guard: float = 0.10,
    input_spec: Optional[InputSpecLike] = None,
    timing: CircuitTiming = CircuitTiming(),
    allow_fallback_bias_range: bool = True,
    fallback_bias_scale_span: tuple[float, float] = (0.7, 1.3),
) -> str:
    """Render a netlist preview for a selected margin_df row without running WRSpice."""
    row = margin_df.iloc[int(row_number)].to_dict()
    idx = margin_df.index[int(row_number)]
    source_idx = int(idx) if isinstance(idx, (int, np.integer)) else None
    design = design_from_margin_row(
        row,
        j1_area_um2=j1_area_um2,
        j1_diameter_um=j1_diameter_um,
        j3_area_scale=j3_area_scale,
        allow_fallback_bias_range=allow_fallback_bias_range,
        fallback_bias_scale_span=fallback_bias_scale_span,
        source_row_index=source_idx,
    )
    bias_scale = design.analytic_bias_scale_center or 1.0
    spec = resolve_input_spec(
        input_spec,
        design=design,
        process=process,
        bias_scale=bias_scale,
        sample=ProcessSample(),
        variation=None,
        input_guard=input_guard,
    )
    return render_dcsfq_netlist(
        design,
        process=process,
        iin_a=spec.high_iin_a,
        bias_scale=bias_scale,
        timing=timing,
    )


render_preview_from_sweep_df = render_preview_from_margin_df



def timing_for_input_width(
    timing: CircuitTiming,
    input_width_s: float,
    *,
    after_time_s: Optional[float] = None,
    single_pulse: bool = True,
) -> CircuitTiming:
    """Return a CircuitTiming with updated pulse width and simulation stop time.

    ``after_time_s`` defaults to preserving the amount of post-pulse time in
    the supplied timing object.  When ``single_pulse`` is true, the PULSE period
    is moved beyond the stop time to prevent a second input edge from entering
    the ``after`` diagnostic window.
    """
    width = float(input_width_s)
    if width <= 0:
        raise ValueError("input_width_s must be positive")
    old_fall_end = float(timing.input_delay_s + timing.input_rise_s + timing.input_width_s + timing.input_fall_s)
    if after_time_s is None:
        after_time_s = max(float(timing.tstep_s), float(timing.tstop_s) - old_fall_end)
    new_fall_end = float(timing.input_delay_s + timing.input_rise_s + width + timing.input_fall_s)
    tstop = new_fall_end + float(after_time_s)
    period = float(timing.input_period_s)
    if single_pulse:
        period = max(period, tstop + max(float(timing.input_delay_s), 10.0 * float(timing.tstep_s)))
    else:
        period = max(period, width + float(timing.input_rise_s + timing.input_fall_s) + 10.0 * float(timing.tstep_s))
    return replace(timing, input_width_s=width, tstop_s=tstop, input_period_s=period)


def fixed_pulse_width_amplitude_sweep(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    pulse_widths_s: Sequence[float],
    input_currents_a: Optional[Sequence[float]] = None,
    input_etas: Optional[Sequence[float]] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    workers: int = 1,
    timing: CircuitTiming = CircuitTiming(),
    after_time_s: Optional[float] = None,
    single_pulse: bool = True,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    rng: np.random.Generator | int | None = None,
    fail_on_error: bool = False,
    include_stage_areas: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sweep fixed bias over input pulse width and amplitude.

    This study is intended to quantify DCSFQ bandwidth/timing sensitivity.  For
    each pulse width, the transient stop time and PULSE period are adjusted via
    ``timing_for_input_width`` so the diagnostic windows cover before/ramp/hold/
    ramp-down/after for that specific width.  With process variation, each
    width/amplitude point returns a pass probability over ``n_mc`` samples.
    """
    currents = _resolve_input_current_grid(design=design, process=process, input_currents_a=input_currents_a, input_etas=input_etas)
    if variation is not None and int(n_mc) > 0:
        samples = draw_process_samples(int(n_mc), variation, rng=rng)
    else:
        variation = None
        samples = [ProcessSample()]

    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for pw in pulse_widths_s:
        tt = timing_for_input_width(timing, float(pw), after_time_s=after_time_s, single_pulse=single_pulse)
        for ia in currents:
            for sid, sample in enumerate(samples):
                jobs.append(dict(
                    design=design,
                    process=process,
                    bias_scale=float(bias_scale),
                    iin_a=float(ia),
                    input_spec=input_spec,
                    input_guard=input_guard,
                    expected_pulse_mode=expected_pulse_mode,
                    timing=tt,
                    sample=sample,
                    variation=variation,
                    wrspice_command=wrspice_command,
                    pywrspice_path=pywrspice_path,
                    fail_on_error=fail_on_error,
                    return_waveform=False,
                ))
                meta.append({"pulse_width_s": float(pw), "pulse_width_ps": float(pw) * 1e12, "tstop_s": float(tt.tstop_s), "input_period_s": float(tt.input_period_s), "iin_a": float(ia), "sample_id": sid})

    if workers == 1:
        results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="pulse width/amplitude sweep", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="pulse width/amplitude sweep", enabled=show_progress))

    sample_rows: list[dict[str, Any]] = []
    for r, m in zip(results, meta):
        rr = dict(r)
        rr.update(m)
        sample_rows.append(flatten_stage_result(rr, include_stage_areas=include_stage_areas))
    sample_df = pd.DataFrame(sample_rows)

    summary_rows: list[dict[str, Any]] = []
    for (pw, ia), g in sample_df.groupby(["pulse_width_s", "iin_a"], dropna=False):
        pass_prob = float(g["pass"].astype(bool).mean()) if len(g) else np.nan
        exemplar = g.iloc[0].to_dict()
        row = {
            "bias_scale": float(bias_scale),
            "pulse_width_s": float(pw),
            "pulse_width_ps": float(pw) * 1e12,
            "iin_a": float(ia),
            "iin_eta": float(ia) / max(design.ic_ref_a(process), 1e-30),
            "n_samples": int(len(g)),
            "pass_probability": pass_prob,
            "pass": bool(pass_prob >= 0.5),
            "tstop_s": float(exemplar.get("tstop_s", np.nan)),
            "input_period_s": float(exemplar.get("input_period_s", np.nan)),
        }
        fails = g[~g["pass"].astype(bool)] if "pass" in g else pd.DataFrame()
        if len(fails):
            row["dominant_failure_reasons"] = str(fails["failure_reasons"].mode().iloc[0]) if "failure_reasons" in fails else ""
            rep = fails.iloc[0].to_dict()
        else:
            row["dominant_failure_reasons"] = ""
            rep = exemplar
        for k, v in rep.items():
            if k.endswith("_count") or k.endswith("_first_stage") or k.endswith("_first_stage_index") or "_count_" in k or k.startswith("work_") or k.startswith("abs_work_"):
                row[f"representative_{k}"] = v
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values(["pulse_width_s", "iin_a"]).reset_index(drop=True)
    return summary_df, {"sample_df": sample_df, "raw_results": results, "samples": samples, "sweep_type": "pulse_width_amplitude", "bias_scale": float(bias_scale)}


def plot_operating_map_points(
    df: pd.DataFrame,
    *,
    x: str = "bias_scale",
    y: str = "iin_eta",
    value: str = "pass_probability",
    ax: Any = None,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    **scatter_kwargs: Any,
) -> Any:
    """Plot pass/fail or pass-probability operating-map points.

    This helper intentionally uses a scatter plot rather than interpolation so
    that fixed-grid and adaptive samples remain visually distinguishable and no
    false boundary geometry is introduced by the plotting routine.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(s=40)
    kwargs.update(scatter_kwargs)
    sc = ax.scatter(df[x], df[y], c=df[value], **kwargs)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or value)
    if show_colorbar:
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(value)
    return ax


def plot_operating_map_interpolation(
    df: pd.DataFrame,
    *,
    x: str = "bias_scale",
    y: str = "iin_eta",
    value: str = "pass_probability",
    grid_shape: tuple[int, int] = (200, 200),
    method: str = "linear",
    ax: Any = None,
    title: Optional[str] = None,
    show_points: bool = True,
    show_colorbar: bool = True,
    contour_levels: Optional[Sequence[float]] = (0.5,),
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    **imshow_kwargs: Any,
) -> Any:
    """Plot an interpolated operating map on a rectangular mesh grid.

    This complements ``plot_operating_map_points``.  It is useful for a smooth
    view of fixed-grid or adaptive pass-probability maps, but the optional point
    overlay should be kept enabled when inspecting adaptive data so the actual
    simulated locations remain visible.
    """
    import matplotlib.pyplot as plt
    try:
        from scipy.interpolate import griddata
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy.interpolate.griddata is required for interpolation plots") from exc

    sub = df[[x, y, value]].dropna()
    if len(sub) < 3:
        raise ValueError("Need at least three finite points to interpolate an operating map")
    xx = np.asarray(sub[x], dtype=float)
    yy = np.asarray(sub[y], dtype=float)
    zz = np.asarray(sub[value], dtype=float)
    gx = np.linspace(float(np.nanmin(xx)), float(np.nanmax(xx)), int(grid_shape[0]))
    gy = np.linspace(float(np.nanmin(yy)), float(np.nanmax(yy)), int(grid_shape[1]))
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method=method)
    if method != "nearest" and np.any(~np.isfinite(GZ)):
        GZ_near = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method="nearest")
        GZ = np.where(np.isfinite(GZ), GZ, GZ_near)

    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(origin="lower", aspect="auto", extent=(gx[0], gx[-1], gy[0], gy[-1]), vmin=vmin, vmax=vmax)
    kwargs.update(imshow_kwargs)
    im = ax.imshow(GZ, **kwargs)
    if contour_levels is not None:
        try:
            ax.contour(GX, GY, GZ, levels=list(contour_levels), linewidths=1.0)
        except Exception:
            pass
    if show_points:
        ax.scatter(xx, yy, s=12, facecolors="none", edgecolors="k", linewidths=0.5)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"interpolated {value}")
    if show_colorbar:
        cb = plt.colorbar(im, ax=ax)
        cb.set_label(value)
    return ax


__all__ = [
    "PHI0",
    "ProcessModel",
    "DCSFQDesign",
    "CircuitTiming",
    "VariationModel",
    "ProcessSample",
    "MITLL_RESISTOR_PROCESSES",
    "resistor_scale_for",
    "resistor_variation_metadata",
    "AdaptiveSweepConfig",
    "InputTestSpec",
    "CriticalInputSolution",
    "CriticalConditionInputSpecFactory",
    "junction_area_from_diameter_um",
    "diameter_from_junction_area_um2",
    "dimless_ell_to_henry",
    "henry_to_dimless_ell",
    "jtl_bias_eta_from_phase",
    "normalized_lcpl_current_from_phase_mismatch",
    "nominal_jtl_coupling_eta",
    "draw_process_samples",
    "design_from_margin_row",
    "margin_df_to_designs",
    "input_test_spec_from_margin_row",
    "eta_i_critical_from_bias",
    "effective_normalized_design_parameters",
    "input_test_spec_from_critical_condition",
    "critical_condition_input_spec_factory",
    "resolve_input_spec",
    "render_dcsfq_netlist",
    "run_wrspice_netlist",
    "sfq_pulse_count",
    "junction_voltage",
    "jj_local_jc_scale_for",
    "drive_resistor_values",
    "pulse_work_metrics",
    "PULSE_STAGE_ORDER",
    "PULSE_STAGE_INDEX",
    "DEFAULT_SWITCHING_JUNCTIONS",
    "pulse_stage_windows",
    "extract_stage_switching_counts",
    "classify_dcsfq_stage_operation",
    "flatten_stage_result",
    "synthetic_waveform_from_stage_events",
    "edge_windows",
    "extract_switching_events",
    "classify_edge_switching_response",
    "classify_threshold_response",
    "simulate_logic_case",
    "evaluate_operating_point",
    "fixed_grid_operating_sweep",
    "timing_for_input_width",
    "fixed_pulse_width_amplitude_sweep",
    "propose_delaunay_edge_midpoints",
    "adaptive_operating_sweep_2d",
    "sweep_dynamic_parameters",
    "plot_operating_map_points",
    "plot_operating_map_interpolation",
    "measure_input_threshold_at_bias",
    "measure_input_thresholds_for_biases",
    "nominal_functionality_at_bias",
    "yield_probability_at_bias",
    "initial_bias_grid_from_design",
    "adaptive_1d_sweep",
    "estimate_interval_above_threshold",
    "adaptive_bias_margin_for_design",
    "adaptive_yield_for_design",
    "analyze_margin_df_in_wrspice",
    "render_preview_from_margin_df",
]

# =============================================================================
# Version 15 patch layer
# =============================================================================
# The definitions below intentionally override selected v14 functions.  Keeping
# the patch layer at module scope avoids multiprocessing pickle issues and makes
# the changes easy to audit against v14.


_PULSE_WORK_METRIC_COLUMNS = [
    "work_nb_j", "abs_work_nb_j", "work_n2_j", "abs_work_n2_j",
    "work_total_j", "abs_work_total_j",
    "work_nb_ic_phi0", "abs_work_nb_ic_phi0",
    "work_n2_ic_phi0", "abs_work_n2_ic_phi0",
    "work_total_ic_phi0", "abs_work_total_ic_phi0",
]

_PULSE_WORK_AUX_COLUMNS = [
    "pulse_work_t0_s", "pulse_work_t1_s", "rbias_ohm", "rin_ohm", "ic_phi0_ref_j",
]


def _operating_axis_values(
    design: DCSFQDesign,
    process: ProcessModel,
    *,
    bias_scale: float,
    iin_a: float,
) -> dict[str, float]:
    """Nominal dimensional and dimensionless operating coordinates."""
    ic_ref = float(design.ic_ref_a(process))
    bias_current_a = float(design.nominal_bias_a(process)) * float(bias_scale)
    eta_b = float(design.eta_b) * float(bias_scale)
    iin_a = float(iin_a)
    return {
        "eta_b": eta_b,
        "bias_current_a": bias_current_a,
        "bias_current_uA": bias_current_a * 1.0e6,
        "bias_uA": bias_current_a * 1.0e6,
        "input_current_a": iin_a,
        "input_current_uA": iin_a * 1.0e6,
        "iin_uA": iin_a * 1.0e6,
        "input_eta": iin_a / max(ic_ref, 1.0e-30),
        "iin_eta": iin_a / max(ic_ref, 1.0e-30),
        "ic_ref_a": ic_ref,
        "ic_ref_uA": ic_ref * 1.0e6,
    }


def _augment_operating_axes_inplace(row: dict[str, Any], design: DCSFQDesign, process: ProcessModel) -> dict[str, Any]:
    """Add plotting-axis columns to a result row when bias/input are present."""
    if "bias_scale" in row and "iin_a" in row:
        row.update(_operating_axis_values(design, process, bias_scale=float(row["bias_scale"]), iin_a=float(row["iin_a"])))
    if "input_threshold_a" in row and row.get("input_threshold_a") is not None:
        try:
            thr = float(row["input_threshold_a"])
            row["input_threshold_uA"] = thr * 1.0e6
            row["threshold_current_uA"] = thr * 1.0e6
            row["input_threshold_eta"] = thr / max(float(design.ic_ref_a(process)), 1.0e-30)
        except Exception:
            pass
    return row


def _mean_work_metric_values(df: pd.DataFrame) -> dict[str, float]:
    """Return mean/std work metrics for a group of sample rows."""
    out: dict[str, float] = {}
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return out
    for col in _PULSE_WORK_AUX_COLUMNS + _PULSE_WORK_METRIC_COLUMNS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            out[col] = float(vals.mean()) if vals.notna().any() else np.nan
            if col in _PULSE_WORK_METRIC_COLUMNS:
                out[f"{col}_std"] = float(vals.std(ddof=0)) if len(vals.dropna()) > 1 else 0.0
    return out


# Preserve v14 entry points so v15 wrappers can call them.
_evaluate_operating_point_v14 = evaluate_operating_point
_pulse_work_metrics_v14 = pulse_work_metrics


def pulse_work_metrics(
    df: pd.DataFrame,
    *,
    timing: CircuitTiming,
    design: DCSFQDesign,
    process: ProcessModel,
    rbias_ohm: float,
    rin_ohm: float,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    time_col: str = "time",
) -> dict[str, float]:
    """Integrate source work delivered at nb and n2 up to end of hold only.

    Version 15 intentionally integrates over

        input_delay <= t <= input_delay + input_rise + input_width

    and excludes the falling-edge/ramp-down interval.  That reports the work
    done *on* the DCSFQ during pulse delivery, without mixing in energy released
    by the circuit while the input ramps back down.
    """
    try:
        t = _waveform_time(df, time_col)
    except Exception:
        return {}
    t0 = float(timing.input_delay_s)
    t1 = float(timing.input_delay_s + timing.input_rise_s + timing.input_width_s)
    mask = (t >= t0) & (t <= t1)
    e0 = float(design.ic_ref_a(process) * PHI0)
    if np.count_nonzero(mask) < 2:
        return {
            "pulse_work_t0_s": t0,
            "pulse_work_t1_s": t1,
            "rbias_ohm": float(rbias_ohm),
            "rin_ohm": float(rin_ohm),
            "ic_phi0_ref_j": e0,
            "work_nb_j": 0.0,
            "abs_work_nb_j": 0.0,
            "work_n2_j": 0.0,
            "abs_work_n2_j": 0.0,
            "work_total_j": 0.0,
            "abs_work_total_j": 0.0,
            "work_nb_ic_phi0": 0.0,
            "abs_work_nb_ic_phi0": 0.0,
            "work_n2_ic_phi0": 0.0,
            "abs_work_n2_ic_phi0": 0.0,
            "work_total_ic_phi0": 0.0,
            "abs_work_total_ic_phi0": 0.0,
        }
    tw = t[mask]
    vnb = _node_voltage(df, "nb")[mask]
    vn2 = _node_voltage(df, "n2")[mask]
    irbias = _branch_current(df, sense_name="VSENSE_RBIAS", high_node="vbias", low_node="nb", resistance_ohm=rbias_ohm)[mask]
    irin = _branch_current(df, sense_name="VSENSE_RIN", high_node="vin", low_node="n2", resistance_ohm=rin_ohm)[mask]
    p_nb = irbias * vnb
    p_n2 = irin * vn2
    w_nb = float(np.trapezoid(p_nb, tw))
    w_n2 = float(np.trapezoid(p_n2, tw))
    aw_nb = float(np.trapezoid(np.abs(p_nb), tw))
    aw_n2 = float(np.trapezoid(np.abs(p_n2), tw))
    if e0 <= 0:
        e0 = np.nan
    return {
        "pulse_work_t0_s": t0,
        "pulse_work_t1_s": t1,
        "rbias_ohm": float(rbias_ohm),
        "rin_ohm": float(rin_ohm),
        "ic_phi0_ref_j": e0,
        "work_nb_j": w_nb,
        "abs_work_nb_j": aw_nb,
        "work_n2_j": w_n2,
        "abs_work_n2_j": aw_n2,
        "work_total_j": w_nb + w_n2,
        "abs_work_total_j": aw_nb + aw_n2,
        "work_nb_ic_phi0": float(w_nb / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_nb_ic_phi0": float(aw_nb / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "work_n2_ic_phi0": float(w_n2 / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_n2_ic_phi0": float(aw_n2 / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "work_total_ic_phi0": float((w_nb + w_n2) / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
        "abs_work_total_ic_phi0": float((aw_nb + aw_n2) / e0) if np.isfinite(e0) and e0 != 0 else np.nan,
    }


def evaluate_operating_point(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    iin_a: float,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    timing: CircuitTiming = CircuitTiming(),
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    fail_on_error: bool = False,
    return_waveform: bool = False,
) -> dict[str, Any]:
    """v15 wrapper adding dimensional/dimensionless plotting axes."""
    res = _evaluate_operating_point_v14(
        design,
        process=process,
        bias_scale=bias_scale,
        iin_a=iin_a,
        input_spec=input_spec,
        input_guard=input_guard,
        expected_pulse_mode=expected_pulse_mode,
        timing=timing,
        sample=sample,
        variation=variation,
        wrspice_command=wrspice_command,
        pywrspice_path=pywrspice_path,
        fail_on_error=fail_on_error,
        return_waveform=return_waveform,
    )
    return _augment_operating_axes_inplace(res, design, process)


def _evaluate_operating_point_star(kwargs: dict[str, Any]) -> dict[str, Any]:
    return evaluate_operating_point(**kwargs)


def analytic_threshold_curve(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Optional[Sequence[float]] = None,
    bias_range: Optional[tuple[float, float]] = None,
    n: int = 201,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
) -> pd.DataFrame:
    """Return the bias-dependent analytic input-threshold curve.

    The result carries both nominal physical currents in microamps and
    dimensionless coordinates.  It is designed to overlay directly on fixed or
    adaptive transient operating maps.
    """
    if bias_scales is None:
        if bias_range is None:
            lo = design.analytic_bias_scale_min if np.isfinite(design.analytic_bias_scale_min) else 0.7
            hi = design.analytic_bias_scale_max if np.isfinite(design.analytic_bias_scale_max) else 1.3
            bias_range = (float(lo), float(hi))
        bias_scales = np.linspace(float(bias_range[0]), float(bias_range[1]), int(n))
    rows: list[dict[str, Any]] = []
    for bs in bias_scales:
        try:
            spec = resolve_input_spec(
                input_spec,
                design=design,
                process=process,
                bias_scale=float(bs),
                sample=sample,
                variation=variation,
                input_guard=input_guard,
            )
            thr_a = float(spec.threshold_a)
            source = spec.source
        except Exception as exc:
            thr_a = np.nan
            source = f"error: {exc!r}"
        row = {"bias_scale": float(bs), "input_threshold_a": thr_a, "input_threshold_uA": thr_a * 1.0e6, "threshold_current_uA": thr_a * 1.0e6, "input_threshold_eta": thr_a / max(float(design.ic_ref_a(process)), 1.0e-30), "input_spec_source": source}
        row.update(_operating_axis_values(design, process, bias_scale=float(bs), iin_a=thr_a if np.isfinite(thr_a) else 0.0))
        # Restore iin columns as threshold-specific names, while leaving x-axis
        # columns from _operating_axis_values intact.
        row["threshold_eta"] = row["input_threshold_eta"]
        rows.append(row)
    return pd.DataFrame(rows)


def _add_threshold_fields_from_exemplar(row: dict[str, Any], exemplar: Mapping[str, Any], design: DCSFQDesign, process: ProcessModel) -> None:
    for key in ["input_threshold_a", "input_threshold_eta", "expected_pulse", "expected_pulse_mode"]:
        if key in exemplar:
            row[key] = exemplar[key]
    if "input_threshold_a" in row and pd.notna(row["input_threshold_a"]):
        try:
            row["input_threshold_uA"] = float(row["input_threshold_a"]) * 1.0e6
            row["threshold_current_uA"] = float(row["input_threshold_a"]) * 1.0e6
            row["input_threshold_eta"] = float(row["input_threshold_a"]) / max(float(design.ic_ref_a(process)), 1.0e-30)
        except Exception:
            pass


def fixed_grid_operating_sweep(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Sequence[float],
    input_currents_a: Optional[Sequence[float]] = None,
    input_etas: Optional[Sequence[float]] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    workers: int = 1,
    timing: CircuitTiming = CircuitTiming(),
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    rng: np.random.Generator | int | None = None,
    fail_on_error: bool = False,
    include_stage_areas: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fixed 2-D operating map over bias and input current.

    v15 summary rows include nominal physical-axis columns, dimensionless-axis
    columns, and mean pulse-work metrics across Monte-Carlo samples.
    """
    currents = _resolve_input_current_grid(design=design, process=process, input_currents_a=input_currents_a, input_etas=input_etas)
    if variation is not None and int(n_mc) > 0:
        samples = draw_process_samples(int(n_mc), variation, rng=rng)
    else:
        variation = None
        samples = [ProcessSample()]

    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for bs in bias_scales:
        for ia in currents:
            for sid, sample in enumerate(samples):
                jobs.append(dict(
                    design=design,
                    process=process,
                    bias_scale=float(bs),
                    iin_a=float(ia),
                    input_spec=input_spec,
                    input_guard=input_guard,
                    expected_pulse_mode=expected_pulse_mode,
                    timing=timing,
                    sample=sample,
                    variation=variation,
                    wrspice_command=wrspice_command,
                    pywrspice_path=pywrspice_path,
                    fail_on_error=fail_on_error,
                    return_waveform=False,
                ))
                meta.append({"bias_scale": float(bs), "iin_a": float(ia), "sample_id": sid})

    if workers == 1:
        results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="fixed bias/input sweep", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="fixed bias/input sweep", enabled=show_progress))

    sample_rows: list[dict[str, Any]] = []
    for r, m in zip(results, meta):
        rr = dict(r)
        rr["sample_id"] = m["sample_id"]
        flat = flatten_stage_result(rr, include_stage_areas=include_stage_areas)
        _augment_operating_axes_inplace(flat, design, process)
        sample_rows.append(flat)
    sample_df = pd.DataFrame(sample_rows)

    summary_rows: list[dict[str, Any]] = []
    for (bs, ia), g in sample_df.groupby(["bias_scale", "iin_a"], dropna=False):
        pass_prob = float(g["pass"].astype(bool).mean()) if len(g) else np.nan
        exemplar = g.iloc[0].to_dict()
        row = {
            "bias_scale": float(bs),
            "iin_a": float(ia),
            "n_samples": int(len(g)),
            "pass_probability": pass_prob,
            "pass": bool(pass_prob >= 0.5),
        }
        row.update(_operating_axis_values(design, process, bias_scale=float(bs), iin_a=float(ia)))
        _add_threshold_fields_from_exemplar(row, exemplar, design, process)
        row.update(_mean_work_metric_values(g))
        fails = g[~g["pass"].astype(bool)] if "pass" in g else pd.DataFrame()
        if len(fails):
            row["dominant_failure_reasons"] = str(fails["failure_reasons"].mode().iloc[0]) if "failure_reasons" in fails else ""
            rep = fails.iloc[0].to_dict()
        else:
            row["dominant_failure_reasons"] = ""
            rep = exemplar
        for k, v in rep.items():
            if k.endswith("_count") or k.endswith("_first_stage") or k.endswith("_first_stage_index") or "_count_" in k:
                row[f"representative_{k}"] = v
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values(["bias_scale", "iin_a"]).reset_index(drop=True)
    return summary_df, {"sample_df": sample_df, "raw_results": results, "samples": samples}


def _eval_operating_probability(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    iin_a: float,
    input_spec: Optional[InputSpecLike],
    input_guard: float,
    expected_pulse_mode: str,
    variation: Optional[VariationModel],
    samples: Sequence[ProcessSample],
    timing: CircuitTiming,
    wrspice_command: str,
    pywrspice_path: Optional[str | os.PathLike[str]],
    fail_on_error: bool,
    workers: int = 1,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Evaluate pass probability at one operating point with mean work metrics."""
    jobs: list[dict[str, Any]] = []
    for sample in samples:
        jobs.append(dict(
            design=design,
            process=process,
            bias_scale=float(bias_scale),
            iin_a=float(iin_a),
            input_spec=input_spec,
            input_guard=input_guard,
            expected_pulse_mode=expected_pulse_mode,
            timing=timing,
            sample=sample,
            variation=variation,
            wrspice_command=wrspice_command,
            pywrspice_path=pywrspice_path,
            fail_on_error=fail_on_error,
        ))
    if int(workers) == 1 or len(jobs) <= 1:
        raw_results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="MC samples", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            raw_results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="MC samples", enabled=show_progress))

    rows = []
    for sid, r in enumerate(raw_results):
        rr = dict(r)
        rr["sample_id"] = sid
        flat = flatten_stage_result(rr)
        _augment_operating_axes_inplace(flat, design, process)
        rows.append(flat)
    df = pd.DataFrame(rows)
    prob = float(df["pass"].astype(bool).mean()) if len(df) else np.nan
    row: dict[str, Any] = {
        "bias_scale": float(bias_scale),
        "iin_a": float(iin_a),
        "value": prob,
        "pass_probability": prob,
        "pass": bool(prob >= 0.5),
        "sample_df": df,
    }
    row.update(_operating_axis_values(design, process, bias_scale=float(bias_scale), iin_a=float(iin_a)))
    if len(df):
        exemplar = df.iloc[0].to_dict()
        _add_threshold_fields_from_exemplar(row, exemplar, design, process)
        row.update(_mean_work_metric_values(df))
    return row


def fixed_pulse_width_amplitude_sweep(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scale: float,
    pulse_widths_s: Sequence[float],
    input_currents_a: Optional[Sequence[float]] = None,
    input_etas: Optional[Sequence[float]] = None,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    expected_pulse_mode: str = "always",
    variation: Optional[VariationModel] = None,
    n_mc: int = 0,
    workers: int = 1,
    timing: CircuitTiming = CircuitTiming(),
    after_time_s: Optional[float] = None,
    single_pulse: bool = True,
    wrspice_command: str = "/usr/local/xictools/bin/wrspice",
    pywrspice_path: Optional[str | os.PathLike[str]] = None,
    rng: np.random.Generator | int | None = None,
    fail_on_error: bool = False,
    include_stage_areas: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sweep fixed bias over input pulse width and amplitude.

    v15 summary rows include mean pulse-work metrics across process samples.
    """
    currents = _resolve_input_current_grid(design=design, process=process, input_currents_a=input_currents_a, input_etas=input_etas)
    if variation is not None and int(n_mc) > 0:
        samples = draw_process_samples(int(n_mc), variation, rng=rng)
    else:
        variation = None
        samples = [ProcessSample()]

    jobs: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for pw in pulse_widths_s:
        tt = timing_for_input_width(timing, float(pw), after_time_s=after_time_s, single_pulse=single_pulse)
        for ia in currents:
            for sid, sample in enumerate(samples):
                jobs.append(dict(
                    design=design,
                    process=process,
                    bias_scale=float(bias_scale),
                    iin_a=float(ia),
                    input_spec=input_spec,
                    input_guard=input_guard,
                    expected_pulse_mode=expected_pulse_mode,
                    timing=tt,
                    sample=sample,
                    variation=variation,
                    wrspice_command=wrspice_command,
                    pywrspice_path=pywrspice_path,
                    fail_on_error=fail_on_error,
                    return_waveform=False,
                ))
                meta.append({"pulse_width_s": float(pw), "pulse_width_ps": float(pw) * 1e12, "tstop_s": float(tt.tstop_s), "input_period_s": float(tt.input_period_s), "iin_a": float(ia), "sample_id": sid})

    if workers == 1:
        results = [evaluate_operating_point(**job) for job in _iter_progress(jobs, total=len(jobs), desc="pulse width/amplitude sweep", enabled=show_progress)]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(_iter_progress(ex.map(_evaluate_operating_point_star, jobs), total=len(jobs), desc="pulse width/amplitude sweep", enabled=show_progress))

    sample_rows: list[dict[str, Any]] = []
    for r, m in zip(results, meta):
        rr = dict(r)
        rr.update(m)
        flat = flatten_stage_result(rr, include_stage_areas=include_stage_areas)
        _augment_operating_axes_inplace(flat, design, process)
        sample_rows.append(flat)
    sample_df = pd.DataFrame(sample_rows)

    summary_rows: list[dict[str, Any]] = []
    for (pw, ia), g in sample_df.groupby(["pulse_width_s", "iin_a"], dropna=False):
        pass_prob = float(g["pass"].astype(bool).mean()) if len(g) else np.nan
        exemplar = g.iloc[0].to_dict()
        row = {
            "bias_scale": float(bias_scale),
            "pulse_width_s": float(pw),
            "pulse_width_ps": float(pw) * 1e12,
            "iin_a": float(ia),
            "n_samples": int(len(g)),
            "pass_probability": pass_prob,
            "pass": bool(pass_prob >= 0.5),
            "tstop_s": float(exemplar.get("tstop_s", np.nan)),
            "input_period_s": float(exemplar.get("input_period_s", np.nan)),
        }
        row.update(_operating_axis_values(design, process, bias_scale=float(bias_scale), iin_a=float(ia)))
        _add_threshold_fields_from_exemplar(row, exemplar, design, process)
        row.update(_mean_work_metric_values(g))
        fails = g[~g["pass"].astype(bool)] if "pass" in g else pd.DataFrame()
        if len(fails):
            row["dominant_failure_reasons"] = str(fails["failure_reasons"].mode().iloc[0]) if "failure_reasons" in fails else ""
            rep = fails.iloc[0].to_dict()
        else:
            row["dominant_failure_reasons"] = ""
            rep = exemplar
        for k, v in rep.items():
            if k.endswith("_count") or k.endswith("_first_stage") or k.endswith("_first_stage_index") or "_count_" in k:
                row[f"representative_{k}"] = v
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values(["pulse_width_s", "iin_a"]).reset_index(drop=True)
    return summary_df, {"sample_df": sample_df, "raw_results": results, "samples": samples, "sweep_type": "pulse_width_amplitude", "bias_scale": float(bias_scale)}


def _axis_columns_for_mode(axis_mode: str, x: Optional[str], y: Optional[str]) -> tuple[str, str, str, str]:
    mode = str(axis_mode).lower()
    if x is not None and y is not None:
        return x, y, x, y
    if mode in {"dimensionless", "eta", "normalized"}:
        return x or "eta_b", y or "iin_eta", r"$\eta_b$", r"$\eta_{in}$"
    if mode in {"microamps", "ua", "current"}:
        return x or "bias_current_uA", y or "iin_uA", "Bias current (µA)", "Input current (µA)"
    if mode in {"raw", "legacy"}:
        return x or "bias_scale", y or "iin_eta", "bias_scale", r"$\eta_{in}$"
    raise ValueError("axis_mode must be 'dimensionless', 'microamps', or 'raw'")


def plot_analytic_threshold_overlay(
    ax: Any,
    threshold_df: pd.DataFrame,
    *,
    axis_mode: str = "raw",
    x: Optional[str] = None,
    y: Optional[str] = None,
    label: str = "analytic threshold",
    **plot_kwargs: Any,
) -> Any:
    """Overlay a bias-dependent analytic threshold curve on an operating map."""
    xcol, ycol, _, _ = _axis_columns_for_mode(axis_mode, x, y)
    if y is None:
        if str(axis_mode).lower() in {"microamps", "ua", "current"}:
            ycol = "input_threshold_uA"
        elif str(axis_mode).lower() in {"dimensionless", "eta", "normalized"}:
            ycol = "input_threshold_eta"
    kwargs = dict(linewidth=2.0, label=label)
    kwargs.update(plot_kwargs)
    ax.plot(threshold_df[xcol], threshold_df[ycol], **kwargs)
    if label:
        ax.legend(loc="best")
    return ax


def plot_operating_map_points(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    ax: Any = None,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    **scatter_kwargs: Any,
) -> Any:
    """Plot operating-map points with dimensional or dimensionless axes."""
    import matplotlib.pyplot as plt

    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode(axis_mode, x, y)
    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(s=40)
    kwargs.update(scatter_kwargs)
    sc = ax.scatter(df[xcol], df[ycol], c=df[value], **kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if threshold_df is not None:
        plot_analytic_threshold_overlay(ax, threshold_df, axis_mode=axis_mode)
    if show_colorbar:
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(value)
    return ax


def plot_operating_map_interpolation(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    grid_shape: tuple[int, int] = (200, 200),
    method: str = "linear",
    ax: Any = None,
    title: Optional[str] = None,
    show_points: bool = True,
    show_colorbar: bool = True,
    contour_levels: Optional[Sequence[float]] = (0.5,),
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    **imshow_kwargs: Any,
) -> Any:
    """Plot an interpolated operating map with optional threshold overlay.

    ``axis_mode='dimensionless'`` uses (eta_b, eta_in).  ``axis_mode='microamps'``
    uses physical current axes in microamps.  Explicit ``x`` and ``y`` override
    the axis-mode defaults.
    """
    import matplotlib.pyplot as plt
    try:
        from scipy.interpolate import griddata
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy.interpolate.griddata is required for interpolation plots") from exc

    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode(axis_mode, x, y)
    sub = df[[xcol, ycol, value]].dropna()
    if len(sub) < 3:
        raise ValueError("Need at least three finite points to interpolate an operating map")
    xx = np.asarray(sub[xcol], dtype=float)
    yy = np.asarray(sub[ycol], dtype=float)
    zz = np.asarray(sub[value], dtype=float)
    gx = np.linspace(float(np.nanmin(xx)), float(np.nanmax(xx)), int(grid_shape[0]))
    gy = np.linspace(float(np.nanmin(yy)), float(np.nanmax(yy)), int(grid_shape[1]))
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method=method)
    if method != "nearest" and np.any(~np.isfinite(GZ)):
        GZ_near = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method="nearest")
        GZ = np.where(np.isfinite(GZ), GZ, GZ_near)

    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(origin="lower", aspect="auto", extent=(gx[0], gx[-1], gy[0], gy[-1]), vmin=vmin, vmax=vmax)
    kwargs.update(imshow_kwargs)
    im = ax.imshow(GZ, **kwargs)
    if contour_levels is not None:
        try:
            ax.contour(GX, GY, GZ, levels=list(contour_levels), linewidths=1.0)
        except Exception:
            pass
    if show_points:
        ax.scatter(xx, yy, s=12, facecolors="none", edgecolors="k", linewidths=0.5)
    if threshold_df is not None:
        plot_analytic_threshold_overlay(ax, threshold_df, axis_mode=axis_mode)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if show_colorbar:
        cb = plt.colorbar(im, ax=ax)
        cb.set_label(value)
    return ax


# =============================================================================
# Version 16 patch layer
# =============================================================================
# Robust plotting-column normalization for operating-map and analytic-threshold
# dataframes.  v15 added eta_b/input-current axis columns to sweep summaries,
# but threshold curves produced by older notebook cells or older helper versions
# can carry aliases such as eta_b_applied, threshold_eta, or bias_eta.  These
# helpers keep plotting functions tolerant of those equivalent conventions.

_COLUMN_ALIASES_V16: dict[str, list[str]] = {
    "eta_b": ["eta_b", "eta_b_applied", "bias_eta", "ib_eta", "η_b", "analytic_eta_b", "nominal_eta_b", "eta_b_nominal"],
    "iin_eta": ["iin_eta", "input_eta", "eta_in", "input_current_eta", "η_in", "eta_i", "input_threshold_eta", "threshold_eta"],
    "input_threshold_eta": ["input_threshold_eta", "threshold_eta", "eta_i_threshold", "eta_i_c", "iin_eta", "input_eta", "eta_in"],
    "bias_current_uA": ["bias_current_uA", "bias_uA", "ib_uA", "bias_current_microamp", "bias_current_microamps"],
    "iin_uA": ["iin_uA", "input_current_uA", "input_uA", "iin_microamp", "iin_microamps"],
    "input_threshold_uA": ["input_threshold_uA", "threshold_current_uA", "threshold_uA", "eta_i_threshold_uA", "iin_uA", "input_current_uA"],
    "bias_scale": ["bias_scale", "bias_factor", "ib_scale"],
}


def _first_existing_column_v16(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Return the first available column from a canonical/alias candidate list."""
    if df is None or not isinstance(df, pd.DataFrame):
        return None
    cols = set(map(str, df.columns))
    for c in candidates:
        if c in cols:
            return c
    return None


def ensure_operating_axis_columns(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
) -> pd.DataFrame:
    """Normalize common operating-map column aliases.

    This is deliberately conservative: it only copies already-equivalent columns
    and does not try to infer physical units from a design.  It is useful when a
    dataframe was created by an older helper or by custom notebook code.
    """
    out = df if inplace else df.copy()
    if not isinstance(out, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    for canonical, candidates in _COLUMN_ALIASES_V16.items():
        if canonical not in out.columns:
            src = _first_existing_column_v16(out, candidates)
            if src is not None:
                out[canonical] = out[src]
    # Useful symmetric aliases.
    if "input_eta" not in out.columns and "iin_eta" in out.columns:
        out["input_eta"] = out["iin_eta"]
    if "eta_in" not in out.columns and "iin_eta" in out.columns:
        out["eta_in"] = out["iin_eta"]
    if "input_current_uA" not in out.columns and "iin_uA" in out.columns:
        out["input_current_uA"] = out["iin_uA"]
    if "threshold_eta" not in out.columns and "input_threshold_eta" in out.columns:
        out["threshold_eta"] = out["input_threshold_eta"]
    if "threshold_current_uA" not in out.columns and "input_threshold_uA" in out.columns:
        out["threshold_current_uA"] = out["input_threshold_uA"]
    if "eta_b_applied" not in out.columns and "eta_b" in out.columns:
        out["eta_b_applied"] = out["eta_b"]
    return out


def _resolve_axis_column_v16(
    df: pd.DataFrame,
    canonical: str,
    *,
    role: str = "map",
    explicit: Optional[str] = None,
) -> str:
    """Resolve a plotting column with helpful fallback/error messages."""
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"Requested plotting column {explicit!r} is not present. Available columns: {list(df.columns)}")
        return explicit
    candidates = list(_COLUMN_ALIASES_V16.get(canonical, [canonical]))
    if role == "threshold_y":
        if canonical in {"iin_eta", "input_threshold_eta"}:
            candidates = _COLUMN_ALIASES_V16["input_threshold_eta"]
        elif canonical in {"iin_uA", "input_threshold_uA"}:
            candidates = _COLUMN_ALIASES_V16["input_threshold_uA"]
    col = _first_existing_column_v16(df, candidates)
    if col is None:
        raise KeyError(
            f"Could not find a column for canonical axis {canonical!r}. "
            f"Tried aliases {candidates}. Available columns: {list(df.columns)}"
        )
    return col


def _axis_columns_for_mode_v16(
    df: pd.DataFrame,
    axis_mode: str,
    x: Optional[str],
    y: Optional[str],
    *,
    threshold: bool = False,
) -> tuple[str, str, str, str]:
    """Resolve actual dataframe columns and labels for map/threshold plotting."""
    mode = str(axis_mode).lower()
    if x is not None and y is not None:
        return _resolve_axis_column_v16(df, x, explicit=x), _resolve_axis_column_v16(df, y, explicit=y), x, y
    if mode in {"dimensionless", "eta", "normalized"}:
        xcol = _resolve_axis_column_v16(df, "eta_b", explicit=x)
        ycanon = "input_threshold_eta" if threshold and y is None else "iin_eta"
        ycol = _resolve_axis_column_v16(df, ycanon, role="threshold_y" if threshold else "map", explicit=y)
        return xcol, ycol, r"$\eta_b$", r"$\eta_{in}$"
    if mode in {"microamps", "ua", "current"}:
        xcol = _resolve_axis_column_v16(df, "bias_current_uA", explicit=x)
        ycanon = "input_threshold_uA" if threshold and y is None else "iin_uA"
        ycol = _resolve_axis_column_v16(df, ycanon, role="threshold_y" if threshold else "map", explicit=y)
        return xcol, ycol, "Bias current (µA)", "Input current (µA)"
    if mode in {"raw", "legacy"}:
        xcol = _resolve_axis_column_v16(df, "bias_scale", explicit=x)
        ycanon = "input_threshold_eta" if threshold and y is None else "iin_eta"
        ycol = _resolve_axis_column_v16(df, ycanon, role="threshold_y" if threshold else "map", explicit=y)
        return xcol, ycol, "bias_scale", r"$\eta_{in}$"
    raise ValueError("axis_mode must be 'dimensionless', 'microamps', or 'raw'")


# Preserve v15 helper for external users who may have imported it directly.
_axis_columns_for_mode_v15 = _axis_columns_for_mode


def _axis_columns_for_mode(axis_mode: str, x: Optional[str], y: Optional[str]) -> tuple[str, str, str, str]:
    """Backward-compatible canonical axis defaults.

    For actual dataframe plotting with aliases, v16 plotting helpers call
    _axis_columns_for_mode_v16.  This function remains for compatibility with
    code that expects canonical column names.
    """
    mode = str(axis_mode).lower()
    if x is not None and y is not None:
        return x, y, x, y
    if mode in {"dimensionless", "eta", "normalized"}:
        return x or "eta_b", y or "iin_eta", r"$\eta_b$", r"$\eta_{in}$"
    if mode in {"microamps", "ua", "current"}:
        return x or "bias_current_uA", y or "iin_uA", "Bias current (µA)", "Input current (µA)"
    if mode in {"raw", "legacy"}:
        return x or "bias_scale", y or "iin_eta", "bias_scale", r"$\eta_{in}$"
    raise ValueError("axis_mode must be 'dimensionless', 'microamps', or 'raw'")


# Preserve v15 threshold helper, then override with alias-tolerant version.
plot_analytic_threshold_overlay_v15 = plot_analytic_threshold_overlay


def plot_analytic_threshold_overlay(
    ax: Any,
    threshold_df: pd.DataFrame,
    *,
    axis_mode: str = "raw",
    x: Optional[str] = None,
    y: Optional[str] = None,
    label: str = "analytic threshold",
    **plot_kwargs: Any,
) -> Any:
    """Overlay an analytic threshold curve, accepting common column aliases.

    In particular, dimensionless threshold data may use either eta_b or
    eta_b_applied on the x-axis and input_threshold_eta, threshold_eta, or
    iin_eta on the y-axis.
    """
    tdf = ensure_operating_axis_columns(threshold_df, inplace=False)
    xcol, ycol, _, _ = _axis_columns_for_mode_v16(tdf, axis_mode, x, y, threshold=True)
    kwargs = dict(linewidth=2.0, label=label)
    kwargs.update(plot_kwargs)
    ax.plot(tdf[xcol], tdf[ycol], **kwargs)
    if label:
        ax.legend(loc="best")
    return ax


# Preserve v15 plotting helpers, then override with alias-tolerant versions.
plot_operating_map_points_v15 = plot_operating_map_points
plot_operating_map_interpolation_v15 = plot_operating_map_interpolation


def plot_operating_map_points(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    ax: Any = None,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    **scatter_kwargs: Any,
) -> Any:
    """Plot operating-map points with robust dataframe-column aliases."""
    import matplotlib.pyplot as plt

    mdf = ensure_operating_axis_columns(df, inplace=False)
    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode_v16(mdf, axis_mode, x, y, threshold=False)
    if value not in mdf.columns:
        raise KeyError(f"Value column {value!r} is not present. Available columns: {list(mdf.columns)}")
    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(s=40)
    kwargs.update(scatter_kwargs)
    sc = ax.scatter(mdf[xcol], mdf[ycol], c=mdf[value], **kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if threshold_df is not None:
        plot_analytic_threshold_overlay(ax, threshold_df, axis_mode=axis_mode)
    if show_colorbar:
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(value)
    return ax


def plot_operating_map_interpolation(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    grid_shape: tuple[int, int] = (200, 200),
    method: str = "linear",
    ax: Any = None,
    title: Optional[str] = None,
    show_points: bool = True,
    show_colorbar: bool = True,
    contour_levels: Optional[Sequence[float]] = (0.5,),
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    **imshow_kwargs: Any,
) -> Any:
    """Plot an interpolated operating map with robust dataframe-column aliases."""
    import matplotlib.pyplot as plt
    try:
        from scipy.interpolate import griddata
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy.interpolate.griddata is required for interpolation plots") from exc

    mdf = ensure_operating_axis_columns(df, inplace=False)
    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode_v16(mdf, axis_mode, x, y, threshold=False)
    if value not in mdf.columns:
        raise KeyError(f"Value column {value!r} is not present. Available columns: {list(mdf.columns)}")
    sub = mdf[[xcol, ycol, value]].dropna()
    if len(sub) < 3:
        raise ValueError("Need at least three finite points to interpolate an operating map")
    xx = np.asarray(sub[xcol], dtype=float)
    yy = np.asarray(sub[ycol], dtype=float)
    zz = np.asarray(sub[value], dtype=float)
    gx = np.linspace(float(np.nanmin(xx)), float(np.nanmax(xx)), int(grid_shape[0]))
    gy = np.linspace(float(np.nanmin(yy)), float(np.nanmax(yy)), int(grid_shape[1]))
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method=method)
    if method != "nearest" and np.any(~np.isfinite(GZ)):
        GZ_near = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method="nearest")
        GZ = np.where(np.isfinite(GZ), GZ, GZ_near)

    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(origin="lower", aspect="auto", extent=(gx[0], gx[-1], gy[0], gy[-1]), vmin=vmin, vmax=vmax)
    kwargs.update(imshow_kwargs)
    im = ax.imshow(GZ, **kwargs)
    if contour_levels is not None:
        try:
            ax.contour(GX, GY, GZ, levels=list(contour_levels), linewidths=1.0)
        except Exception:
            pass
    if show_points:
        ax.scatter(xx, yy, s=12, facecolors="none", edgecolors="k", linewidths=0.5)
    if threshold_df is not None:
        plot_analytic_threshold_overlay(ax, threshold_df, axis_mode=axis_mode)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if show_colorbar:
        cb = plt.colorbar(im, ax=ax)
        cb.set_label(value)
    return ax


# v16 threshold curve explicitly includes both canonical and legacy aliases.
analytic_threshold_curve_v15 = analytic_threshold_curve


def analytic_threshold_curve(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Optional[Sequence[float]] = None,
    bias_range: Optional[tuple[float, float]] = None,
    n: int = 201,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
) -> pd.DataFrame:
    df = analytic_threshold_curve_v15(
        design,
        process=process,
        bias_scales=bias_scales,
        bias_range=bias_range,
        n=n,
        input_spec=input_spec,
        input_guard=input_guard,
        sample=sample,
        variation=variation,
    )
    df = ensure_operating_axis_columns(df, inplace=False)
    if "input_threshold_eta" in df.columns:
        df["threshold_eta"] = df["input_threshold_eta"]
    if "input_threshold_uA" in df.columns:
        df["threshold_current_uA"] = df["input_threshold_uA"]
    if "eta_b" in df.columns:
        df["eta_b_applied"] = df["eta_b"]
    return df


# Add new helpers to __all__ if present.
try:
    for _name in [
        "ensure_operating_axis_columns",
        "plot_operating_map_points_v15",
        "plot_operating_map_interpolation_v15",
        "plot_analytic_threshold_overlay_v15",
        "analytic_threshold_curve_v15",
    ]:
        if _name not in __all__:
            __all__.append(_name)
except Exception:
    pass


# =============================================================================
# Version 17 patch layer
# =============================================================================
# Robust unit-axis enrichment for operating-map plotting.  v16 made the plotting
# helpers tolerant of common column aliases, but threshold curves could still be
# missing bias_current_uA even though they carried eta_b and threshold_uA.  This
# layer explicitly converts between dimensionless eta and physical current units
# when a base Ic can be determined from design/process, an explicit ic_ref_a, or
# existing paired eta/current columns.


def _median_finite_ratio_v17(num: Any, den: Any) -> Optional[float]:
    try:
        n = np.asarray(num, dtype=float)
        d = np.asarray(den, dtype=float)
        mask = np.isfinite(n) & np.isfinite(d) & (np.abs(d) > 0)
        if not np.any(mask):
            return None
        r = n[mask] / d[mask]
        r = r[np.isfinite(r) & (r > 0)]
        if r.size == 0:
            return None
        return float(np.nanmedian(r))
    except Exception:
        return None


def _ic_ref_a_from_design_process_v17(
    *,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
) -> Optional[float]:
    if ic_ref_a is not None:
        val = float(ic_ref_a)
        if val > 0 and math.isfinite(val):
            return val
    if design is not None and process is not None:
        try:
            val = float(design.ic_ref_a(process))
            if val > 0 and math.isfinite(val):
                return val
        except Exception:
            pass
    return None


def infer_ic_ref_uA_from_dataframe(
    df: pd.DataFrame,
    *,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
) -> Optional[float]:
    """Infer the base junction current in microamps from a dataframe or design.

    Priority order:
      1. explicit ``ic_ref_a``;
      2. ``design.ic_ref_a(process)``;
      3. stored columns such as ``ic_ref_uA`` or ``ic_ref_a``;
      4. paired columns such as ``input_threshold_uA / input_threshold_eta``,
         ``iin_uA / iin_eta``, or ``bias_current_uA / eta_b``.
    """
    if not isinstance(df, pd.DataFrame):
        return None
    direct = _ic_ref_a_from_design_process_v17(design=design, process=process, ic_ref_a=ic_ref_a)
    if direct is not None:
        return 1.0e6 * direct

    cols = set(map(str, df.columns))
    for col in ["ic_ref_uA", "ic_base_uA", "base_ic_uA", "j1_ic_uA", "ic_uA"]:
        if col in cols:
            vals = np.asarray(df[col], dtype=float)
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size:
                return float(np.nanmedian(vals))
    for col in ["ic_ref_a", "ic_base_a", "base_ic_a", "j1_ic_a", "ic_a"]:
        if col in cols:
            vals = np.asarray(df[col], dtype=float)
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size:
                return float(1.0e6 * np.nanmedian(vals))

    pairs = [
        ("input_threshold_uA", "input_threshold_eta"),
        ("threshold_current_uA", "threshold_eta"),
        ("threshold_uA", "threshold_eta"),
        ("iin_uA", "iin_eta"),
        ("input_current_uA", "input_eta"),
        ("input_current_uA", "eta_in"),
        ("bias_current_uA", "eta_b"),
        ("bias_uA", "eta_b"),
    ]
    for num_col, den_col in pairs:
        if num_col in cols and den_col in cols:
            val = _median_finite_ratio_v17(df[num_col], df[den_col])
            if val is not None:
                return val
    # Current columns in amps paired with eta columns.
    pairs_a = [
        ("input_threshold_a", "input_threshold_eta"),
        ("threshold_current_a", "threshold_eta"),
        ("input_current_a", "iin_eta"),
        ("bias_current_a", "eta_b"),
    ]
    for num_col, den_col in pairs_a:
        if num_col in cols and den_col in cols:
            val_a = _median_finite_ratio_v17(df[num_col], df[den_col])
            if val_a is not None:
                return 1.0e6 * val_a
    return None


def ensure_operating_axis_columns_with_units(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
) -> pd.DataFrame:
    """Normalize axis aliases and, when possible, create physical-current columns.

    ``eta`` currents are converted to microamps using the base J1/J3 critical
    current.  The base current can be supplied explicitly, computed from
    ``design`` and ``process``, or inferred from paired eta/current columns that
    are already in the dataframe.
    """
    out = ensure_operating_axis_columns(df, inplace=inplace)
    ic_ref_uA = infer_ic_ref_uA_from_dataframe(out, design=design, process=process, ic_ref_a=ic_ref_a)
    if ic_ref_uA is not None and math.isfinite(float(ic_ref_uA)) and float(ic_ref_uA) > 0:
        # Store the inferred reference current for later plotting calls.
        if "ic_ref_uA" not in out.columns:
            out["ic_ref_uA"] = float(ic_ref_uA)
        if "ic_ref_a" not in out.columns:
            out["ic_ref_a"] = float(ic_ref_uA) * 1.0e-6

        if "eta_b" in out.columns and "bias_current_uA" not in out.columns:
            out["bias_current_uA"] = np.asarray(out["eta_b"], dtype=float) * float(ic_ref_uA)
        if "bias_current_uA" in out.columns and "bias_current_a" not in out.columns:
            out["bias_current_a"] = np.asarray(out["bias_current_uA"], dtype=float) * 1.0e-6
        if "bias_uA" not in out.columns and "bias_current_uA" in out.columns:
            out["bias_uA"] = out["bias_current_uA"]

        if "iin_eta" in out.columns and "iin_uA" not in out.columns:
            out["iin_uA"] = np.asarray(out["iin_eta"], dtype=float) * float(ic_ref_uA)
        if "iin_uA" in out.columns and "input_current_uA" not in out.columns:
            out["input_current_uA"] = out["iin_uA"]
        if "input_current_uA" in out.columns and "input_current_a" not in out.columns:
            out["input_current_a"] = np.asarray(out["input_current_uA"], dtype=float) * 1.0e-6

        if "input_threshold_eta" in out.columns and "input_threshold_uA" not in out.columns:
            out["input_threshold_uA"] = np.asarray(out["input_threshold_eta"], dtype=float) * float(ic_ref_uA)
        if "input_threshold_uA" in out.columns and "threshold_current_uA" not in out.columns:
            out["threshold_current_uA"] = out["input_threshold_uA"]
        if "threshold_uA" not in out.columns and "input_threshold_uA" in out.columns:
            out["threshold_uA"] = out["input_threshold_uA"]

    # A final alias pass catches any columns created above.
    return ensure_operating_axis_columns(out, inplace=True)


# Preserve v16 unit-blind helper, then override the public normalizer with a
# backward-compatible signature.  Existing calls with only (df, inplace=...) work
# unchanged; new calls can provide design/process/ic_ref_a.
ensure_operating_axis_columns_v16 = ensure_operating_axis_columns


def ensure_operating_axis_columns(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
) -> pd.DataFrame:
    out = ensure_operating_axis_columns_v16(df, inplace=inplace)
    # Avoid infinite recursion by implementing unit fill directly here.
    ic_ref_uA = infer_ic_ref_uA_from_dataframe(out, design=design, process=process, ic_ref_a=ic_ref_a)
    if ic_ref_uA is not None and math.isfinite(float(ic_ref_uA)) and float(ic_ref_uA) > 0:
        if "ic_ref_uA" not in out.columns:
            out["ic_ref_uA"] = float(ic_ref_uA)
        if "ic_ref_a" not in out.columns:
            out["ic_ref_a"] = float(ic_ref_uA) * 1.0e-6
        if "eta_b" in out.columns and "bias_current_uA" not in out.columns:
            out["bias_current_uA"] = np.asarray(out["eta_b"], dtype=float) * float(ic_ref_uA)
        if "bias_current_uA" in out.columns and "bias_current_a" not in out.columns:
            out["bias_current_a"] = np.asarray(out["bias_current_uA"], dtype=float) * 1.0e-6
        if "bias_uA" not in out.columns and "bias_current_uA" in out.columns:
            out["bias_uA"] = out["bias_current_uA"]
        if "iin_eta" in out.columns and "iin_uA" not in out.columns:
            out["iin_uA"] = np.asarray(out["iin_eta"], dtype=float) * float(ic_ref_uA)
        if "iin_uA" in out.columns and "input_current_uA" not in out.columns:
            out["input_current_uA"] = out["iin_uA"]
        if "input_current_uA" in out.columns and "input_current_a" not in out.columns:
            out["input_current_a"] = np.asarray(out["input_current_uA"], dtype=float) * 1.0e-6
        if "input_threshold_eta" in out.columns and "input_threshold_uA" not in out.columns:
            out["input_threshold_uA"] = np.asarray(out["input_threshold_eta"], dtype=float) * float(ic_ref_uA)
        if "input_threshold_uA" in out.columns and "threshold_current_uA" not in out.columns:
            out["threshold_current_uA"] = out["input_threshold_uA"]
        if "threshold_uA" not in out.columns and "input_threshold_uA" in out.columns:
            out["threshold_uA"] = out["input_threshold_uA"]
        if "threshold_eta" not in out.columns and "input_threshold_eta" in out.columns:
            out["threshold_eta"] = out["input_threshold_eta"]
        if "eta_b_applied" not in out.columns and "eta_b" in out.columns:
            out["eta_b_applied"] = out["eta_b"]
    return out


plot_analytic_threshold_overlay_v16 = plot_analytic_threshold_overlay
plot_operating_map_points_v16 = plot_operating_map_points
plot_operating_map_interpolation_v16 = plot_operating_map_interpolation
analytic_threshold_curve_v16 = analytic_threshold_curve


def plot_analytic_threshold_overlay(
    ax: Any,
    threshold_df: pd.DataFrame,
    *,
    axis_mode: str = "raw",
    x: Optional[str] = None,
    y: Optional[str] = None,
    label: str = "analytic threshold",
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
    **plot_kwargs: Any,
) -> Any:
    """Overlay an analytic threshold curve with eta↔µA conversion if needed."""
    tdf = ensure_operating_axis_columns(threshold_df, inplace=False, design=design, process=process, ic_ref_a=ic_ref_a)
    xcol, ycol, _, _ = _axis_columns_for_mode_v16(tdf, axis_mode, x, y, threshold=True)
    kwargs = dict(linewidth=2.0, label=label)
    kwargs.update(plot_kwargs)
    ax.plot(tdf[xcol], tdf[ycol], **kwargs)
    if label:
        ax.legend(loc="best")
    return ax


def plot_operating_map_points(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    ax: Any = None,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
    **scatter_kwargs: Any,
) -> Any:
    """Plot operating-map points with robust aliases and unit conversion."""
    import matplotlib.pyplot as plt

    mdf = ensure_operating_axis_columns(df, inplace=False, design=design, process=process, ic_ref_a=ic_ref_a)
    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode_v16(mdf, axis_mode, x, y, threshold=False)
    if value not in mdf.columns:
        raise KeyError(f"Value column {value!r} is not present. Available columns: {list(mdf.columns)}")
    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(s=40)
    kwargs.update(scatter_kwargs)
    sc = ax.scatter(mdf[xcol], mdf[ycol], c=mdf[value], **kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if threshold_df is not None:
        # Use the same base-current inference context for the overlay.  If no
        # design/process is supplied, the threshold dataframe can still infer Ic
        # from threshold_uA / threshold_eta.
        plot_analytic_threshold_overlay(
            ax,
            threshold_df,
            axis_mode=axis_mode,
            design=design,
            process=process,
            ic_ref_a=ic_ref_a,
        )
    if show_colorbar:
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(value)
    return ax


def plot_operating_map_interpolation(
    df: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    value: str = "pass_probability",
    axis_mode: str = "raw",
    threshold_df: Optional[pd.DataFrame] = None,
    grid_shape: tuple[int, int] = (200, 200),
    method: str = "linear",
    ax: Any = None,
    title: Optional[str] = None,
    show_points: bool = True,
    show_colorbar: bool = True,
    contour_levels: Optional[Sequence[float]] = (0.5,),
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = 1.0,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
    **imshow_kwargs: Any,
) -> Any:
    """Plot interpolated operating map with robust aliases and unit conversion."""
    import matplotlib.pyplot as plt
    try:
        from scipy.interpolate import griddata
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scipy.interpolate.griddata is required for interpolation plots") from exc

    mdf = ensure_operating_axis_columns(df, inplace=False, design=design, process=process, ic_ref_a=ic_ref_a)
    xcol, ycol, xlabel, ylabel = _axis_columns_for_mode_v16(mdf, axis_mode, x, y, threshold=False)
    if value not in mdf.columns:
        raise KeyError(f"Value column {value!r} is not present. Available columns: {list(mdf.columns)}")
    sub = mdf[[xcol, ycol, value]].dropna()
    if len(sub) < 3:
        raise ValueError("Need at least three finite points to interpolate an operating map")
    xx = np.asarray(sub[xcol], dtype=float)
    yy = np.asarray(sub[ycol], dtype=float)
    zz = np.asarray(sub[value], dtype=float)
    gx = np.linspace(float(np.nanmin(xx)), float(np.nanmax(xx)), int(grid_shape[0]))
    gy = np.linspace(float(np.nanmin(yy)), float(np.nanmax(yy)), int(grid_shape[1]))
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method=method)
    if method != "nearest" and np.any(~np.isfinite(GZ)):
        GZ_near = griddata(np.column_stack([xx, yy]), zz, (GX, GY), method="nearest")
        GZ = np.where(np.isfinite(GZ), GZ, GZ_near)

    if ax is None:
        _, ax = plt.subplots()
    kwargs = dict(origin="lower", aspect="auto", extent=(gx[0], gx[-1], gy[0], gy[-1]), vmin=vmin, vmax=vmax)
    kwargs.update(imshow_kwargs)
    im = ax.imshow(GZ, **kwargs)
    if contour_levels is not None:
        try:
            ax.contour(GX, GY, GZ, levels=list(contour_levels), linewidths=1.0)
        except Exception:
            pass
    if show_points:
        ax.scatter(xx, yy, s=12, facecolors="none", edgecolors="k", linewidths=0.5)
    if threshold_df is not None:
        plot_analytic_threshold_overlay(
            ax,
            threshold_df,
            axis_mode=axis_mode,
            design=design,
            process=process,
            ic_ref_a=ic_ref_a,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or value)
    if show_colorbar:
        cb = plt.colorbar(im, ax=ax)
        cb.set_label(value)
    return ax


def analytic_threshold_curve(
    design: DCSFQDesign,
    *,
    process: ProcessModel,
    bias_scales: Optional[Sequence[float]] = None,
    bias_range: Optional[tuple[float, float]] = None,
    n: int = 201,
    input_spec: Optional[InputSpecLike] = None,
    input_guard: float = 0.10,
    sample: ProcessSample = ProcessSample(),
    variation: Optional[VariationModel] = None,
) -> pd.DataFrame:
    """Return analytic threshold curve with canonical eta and µA columns."""
    df = analytic_threshold_curve_v16(
        design,
        process=process,
        bias_scales=bias_scales,
        bias_range=bias_range,
        n=n,
        input_spec=input_spec,
        input_guard=input_guard,
        sample=sample,
        variation=variation,
    )
    return ensure_operating_axis_columns(df, inplace=False, design=design, process=process)


try:
    for _name in [
        "infer_ic_ref_uA_from_dataframe",
        "ensure_operating_axis_columns_with_units",
        "plot_operating_map_points_v16",
        "plot_operating_map_interpolation_v16",
        "plot_analytic_threshold_overlay_v16",
        "analytic_threshold_curve_v16",
    ]:
        if _name not in __all__:
            __all__.append(_name)
except Exception:
    pass

# v17.1 safety: make the compatibility helper call the saved v16 normalizer,
# not the public name, to avoid late-bound recursion when used directly.
def ensure_operating_axis_columns_with_units(
    df: pd.DataFrame,
    *,
    inplace: bool = False,
    design: Optional[DCSFQDesign] = None,
    process: Optional[ProcessModel] = None,
    ic_ref_a: Optional[float] = None,
) -> pd.DataFrame:
    return ensure_operating_axis_columns(df, inplace=inplace, design=design, process=process, ic_ref_a=ic_ref_a)

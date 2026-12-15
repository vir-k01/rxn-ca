from dataclasses import dataclass
from typing import Dict, List, Optional

from ...core.recipe import ReactionRecipe
from ...reactions import ReactionLibrary
from .base_schema import BaseSchema


@dataclass
class HybridUQCheapDoc(BaseSchema):
    """Output of the cheap-ensemble analysis job of the hybrid UQ flow.

    The per-sample cheap traces are in cheap_file (npz: cheap [S, T, P], baseline [T, P], stress [S], phases).
    anchor_libraries[i] is the library with energy sample anchor_ks[i] applied; it is what the anchor runs use.
    gated is True when the target's final cheap fraction barely moves: then there are no anchors.
    gate_switches: diagnostic list of hard-gated reactions samples turn on (rxn_ca.uq.hybrid.gate_switches).
    switch_families / switch_anchor_ks: gate families that branch the target (rxn_ca.uq.switches) and the
    extra anchor samples chosen inside their on-groups; their perturbed libraries are appended to
    anchor_libraries after the quantile anchors, in the same order.
    phase_sigma: energy error per phase (eV/atom) the samples were drawn with, if per-phase (else None),
    and phase_correlation the correlation between phase errors.
    """
    target: str
    n_samples: int
    n_baselines: int
    phases: List[str]
    cheap_file: str
    anchor_ks: List[int]
    anchor_libraries: List[ReactionLibrary]
    gated: bool
    cheap_final_target_mean: float
    cheap_final_target_std: float
    stress_mean: float
    stress_p95: float
    phase_sigma: Optional[Dict[str, float]] = None
    phase_correlation: Optional[float] = None
    gate_switches: Optional[List[dict]] = None
    switch_families: Optional[List[dict]] = None
    switch_anchor_ks: Optional[List[int]] = None
    run_dir: str = None


@dataclass
class HybridUQResultDoc(BaseSchema):
    """Hybrid UQ result for one recipe + library.

    Traces are mass fractions of the solid phases, one value per sweep plus the initial state
    (temperature[i] is the temperature of trace point i). Phases that never reach 0.002 are left out of the
    trace fields. final_per_sample holds every phase's calibrated final fraction for every energy sample.
    The full per-sample traces are in samples_file (npz). anchor_gap is the largest miss of the calibrated
    prediction against its own anchors at the target's final state (above ~0.2 the hybrid is unreliable).
    switch_report lists the detected gate families (rxn_ca.uq.switches) and switch_final_target, present when
    a correction was applied, is the switch-corrected per-sample final fraction of the target. phase_sigma: energy error per phase (eV/atom) the
    samples were drawn with, if per-phase (else None), and phase_correlation the correlation between
    phase errors.
    """
    recipe: ReactionRecipe
    target: str
    n_samples: int
    n_baselines: int
    phases: List[str]
    temperature: List[int]
    baseline: Dict[str, List[float]]
    mean: Dict[str, List[float]]
    std: Dict[str, List[float]]
    q05: Dict[str, List[float]]
    q95: Dict[str, List[float]]
    final_per_sample: Dict[str, List[float]]
    gated: bool
    anchor_ks: List[int]
    anchor_reps: int
    anchor_final: Dict[str, List[float]]
    stress_mean: float
    stress_p95: float
    samples_file: Optional[str] = None
    phase_sigma: Optional[Dict[str, float]] = None
    phase_correlation: Optional[float] = None
    anchor_gap: float = 0.0
    switch_report: Optional[List[dict]] = None
    switch_final_target: Optional[List[float]] = None
    metadata: dict = None
    run_dir: str = None

"""Switch-split correction: fix the hybrid where a hard-gated reaction branches the outcome.

The failure mode (seen with PGOScorer, whose scaled_linear gate is exactly 0 for dG > 0): a reaction that
involves the target sits just above 0 in dG, and a minority of energy samples push it below. The baselines
never fire it, so the cheap estimator carries no events for it and the width calibration cannot create the
second branch. The samples that open the gate end on a different outcome, and the hybrid misses it.

The fix, validated against 100 real perturbed runs per condition on 10 PGOScorer systems (alpha 0), 4 with
transport (alpha 1) and the 696-condition campaign benchmark:

1. ``detect_gate_families``: find the hard gates from the perturbed scores alone. A candidate scores exactly 0
   unperturbed at one of the last temperatures, 5-45 % of samples turn it on, and its reaction involves the
   target (a gate that touches neither side of the target cannot move its final amount). Candidates whose
   on-sets overlap or nest are one physical gate seen through several proxy reactions: they are clustered
   into families.
2. Per family, a few real anchor runs at quantiles of the family's switch score inside the on-group.
3. ``fit_switch_correction``: the correction is applied only when the anchors prove it. The response shape
   (a step, or a trend in the switch score) is chosen by leave-one-out over the anchors, and the fit is kept
   only when its leave-one-out error beats the standard calibrated prediction on those same anchors.
   Single-run noise then cannot trigger a correction.
4. ``apply_switch_correction``: off-samples keep the standard prediction; on-samples get the fit, blended
   back to the standard prediction as the switch score goes to 0.

``run_switch_split`` runs 2-4 serially; the jobflow path picks the anchors in ``cheap_analysis`` and fits in
``calibration`` (rxn_ca.utilities.uq). The correction is for the target's final state, which is what was
validated; the traces keep the width-only calibration.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from ..core.recipe import ReactionRecipe
from ..reactions import ReactionLibrary
from .events import solid_phases
from .perturb import PerturbedScores

FRACTION_LO = 0.05       # smallest share of samples that must turn the gate on
FRACTION_HI = 0.45       # a gate most samples open is not a minority branch
N_LATE_TEMPS = 3         # only gates at the last temperatures can decide the final state
JACCARD = 0.5            # on-set overlap that makes two candidates one family
NESTED = 0.9             # or: the smaller on-set sits inside the larger (same gate, shifted dG)
TOP_FAMILIES = 3         # families tested per condition, direct gates first, then largest on-fraction
HOP_PHASES = 1           # candidates may also touch a solid phase this many reactions away from the target
N_SWITCH_ANCHORS = 5     # real runs per family
ANCHOR_QUANTILES = np.linspace(0.08, 0.95, N_SWITCH_ANCHORS)
CAUSAL_RESID = 0.1       # anchors within this of the standard prediction: not causal, no correction
EPS = 1e-6               # a score above this counts as on


@dataclass
class GateFamily:
    """One hard gate, possibly seen through several proxy reactions with shared on-sets."""
    temp_index: int              # index into scores.temps
    temp: int                    # K
    rxn_ids: List[int]           # members at that temperature
    rep: int                     # the seed member (largest on-fraction)
    reaction: str                # the seed, human-readable
    on: np.ndarray               # (S,) samples that turn the seed on
    fraction: float              # on.mean()
    direct: bool = True          # the seed involves the target itself (False: a one-hop neighbor phase)

    def switch_score(self, scores: PerturbedScores) -> np.ndarray:
        """(S,) the family's switch score: max perturbed score over its members at its temperature."""
        return scores.s[:, self.temp_index, self.rxn_ids].max(1)


def _neighbor_phases(scores: PerturbedScores, library: ReactionLibrary, target: str,
                     hops: int = HOP_PHASES) -> set:
    """Solid phases within `hops` reactions of the target at the late temperatures.

    A gate on a reaction that forms an intermediate can decide the target's final amount too. Growth stays
    inside the solid phases: hopping through a gas (CO2, O2) would connect nearly every reaction.
    """
    solids = set(solid_phases(library.phases))
    near = {target}
    for _ in range(max(0, hops)):
        grown = set(near)
        for it in range(max(0, len(scores.temps) - N_LATE_TEMPS), len(scores.temps)):
            rxns = library.get_rxns_at_temp(int(scores.temps[it]))
            for r in range(scores.s.shape[2]):
                rxn = rxns.get_rxn_by_id(int(r))
                ph = set(rxn.reactants) | set(rxn.products)
                if ph & near:
                    grown |= ph & solids
        near = grown
    return near


def _same_gate(on: np.ndarray, on2: np.ndarray) -> bool:
    """Two on-sets that overlap (Jaccard) or nest are one physical gate seen through two reactions."""
    return ((on & on2).sum() / max(1, (on | on2).sum()) >= JACCARD
            or (on & on2).sum() / max(1, min(on.sum(), on2.sum())) >= NESTED)


def detect_gate_families(scores: PerturbedScores, library: ReactionLibrary, target: str,
                         top: int = TOP_FAMILIES, hops: int = HOP_PHASES) -> List[GateFamily]:
    """Hard gates near the target at the last temperatures, clustered into families.

    Needs no simulation: only the perturbed scores and the library. A candidate's reaction involves the
    target, or (hops=1) a solid phase one reaction away from it. Clustering runs in two passes: direct
    candidates form their families first, exactly as if the indirect ones were never seen (an indirect member
    must not change a direct family's switch score); indirect candidates then seed new families only from
    on-sets no direct family already explains. At most `top` families, direct first; the anchors (causal
    check + leave-one-out) decide whether any family, indirect ones included, is real.
    """
    cands = []  # (direct, fraction, temp_index, rxn_id, on-set)
    near = _neighbor_phases(scores, library, target, hops) if hops else {target}
    for it in range(max(0, len(scores.temps) - N_LATE_TEMPS), len(scores.temps)):
        on = scores.s[:, it, :] > EPS
        frac = on.mean(0)
        hard = scores.s0[it] <= EPS
        rxns = library.get_rxns_at_temp(int(scores.temps[it]))
        for r in np.where(hard & (frac >= FRACTION_LO) & (frac <= FRACTION_HI))[0]:
            rxn = rxns.get_rxn_by_id(int(r))
            direct = target in rxn.reactants or target in rxn.products
            if direct or (set(rxn.reactants) | set(rxn.products)) & near:
                cands.append((direct, float(frac[r]), it, int(r), on[:, r]))
    fams = []
    for want_direct in (True, False):
        pool = sorted([c for c in cands if c[0] == want_direct], key=lambda c: -c[1])
        used = set()
        for direct, frac, it, r, on in pool:
            if len(fams) >= top:
                break
            if (it, r) in used:
                continue
            if not direct and any(_same_gate(on, f.on) for f in fams):
                continue    # the same gate already has a direct family; a duplicate would waste anchors
            members = [(it2, r2) for d2, f2, it2, r2, on2 in pool if (it2, r2) not in used
                       and _same_gate(on, on2)]
            used.update(members)
            rxn = library.get_rxns_at_temp(int(scores.temps[it])).get_rxn_by_id(r)
            fams.append(GateFamily(it, int(scores.temps[it]), [r2 for it2, r2 in members if it2 == it], r,
                                   " + ".join(rxn.reactants) + " -> " + " + ".join(rxn.products), on, frac,
                                   direct))
            if len(fams) >= top:
                break
        if len(fams) >= top:
            break
    return fams


def select_switch_anchors(switch_score: np.ndarray, n: int = N_SWITCH_ANCHORS) -> List[int]:
    """Sample ids at quantiles of the switch score inside the on-group; [] when the on-group is too small."""
    on = np.where(switch_score > EPS)[0]
    if len(on) < n + 2:
        return []
    ks = []
    for q in np.quantile(switch_score[on], ANCHOR_QUANTILES[:n]):
        k = int(on[np.argmin(np.abs(switch_score[on] - q))])
        if k not in ks:
            ks.append(k)
    return ks


def fit_switch_correction(anchor_scores: np.ndarray, anchor_finals: np.ndarray,
                          standard_finals: np.ndarray, causal_resid: float = CAUSAL_RESID) -> Optional[dict]:
    """The correction for one family, or None when the anchors do not support one.

    anchor_scores/anchor_finals: the anchors' switch scores and real target finals (mean over repetitions).
    standard_finals: the standard calibrated prediction at the same samples.
    Shape (step vs trend) and whether to correct at all are decided by leave-one-out over the anchors.
    """
    a_sc, a_y, a_std = (np.asarray(x, dtype=float) for x in (anchor_scores, anchor_finals, standard_finals))
    if len(a_sc) < 3 or np.abs(a_y - a_std).max() < causal_resid:
        return None
    o = np.argsort(a_sc)
    a_sc, a_y, a_std = a_sc[o], a_y[o], a_std[o]
    loo_const = float(np.mean([abs(a_y[i] - np.delete(a_y, i).mean()) for i in range(len(a_y))]))
    loo_trend = float(np.mean([abs(a_y[i] - np.interp(a_sc[i], np.delete(a_sc, i), np.delete(a_y, i)))
                               for i in range(len(a_y))]))
    loo_standard = float(np.abs(a_y - a_std).mean())
    if min(loo_const, loo_trend) >= loo_standard:
        return None
    shape = "const" if loo_const <= loo_trend else "trend"
    return {"shape": shape, "anchor_scores": a_sc.tolist(), "anchor_finals": a_y.tolist(),
            "loo": min(loo_const, loo_trend), "loo_standard": loo_standard}


def apply_switch_correction(standard: np.ndarray, switch_score: np.ndarray, fit: dict) -> np.ndarray:
    """Corrected per-sample target finals: off-samples keep `standard`, on-samples follow the fit.

    Below the lowest anchor the fit blends linearly back to the standard prediction at score 0.
    """
    a_sc, a_y = np.asarray(fit["anchor_scores"]), np.asarray(fit["anchor_finals"])
    level = a_y.mean() if fit["shape"] == "const" else None
    out = np.asarray(standard, dtype=float).copy()
    for i in np.where(switch_score > EPS)[0]:
        x = switch_score[i]
        y = level if level is not None else float(np.interp(x, a_sc, a_y))
        if x <= a_sc[0]:
            w = x / a_sc[0]
            edge = level if level is not None else a_y[0]
            y = (1 - w) * out[i] + w * edge
        out[i] = y
    return out


def warn_anchor_gap(gap: float, threshold: float = 0.2):
    """Warn when the hybrid disagrees with its own anchors at the target by more than `threshold`.

    The gap separates the hybrid's real failures from its successes (every failure seen against brute-force
    ensembles had a gap above 0.2); gate_switches does not, and is a diagnostic only.
    """
    if gap > threshold:
        warnings.warn(f"hybrid UQ: the calibrated prediction misses its own anchors at the target by up to "
                      f"{gap:.2f} mass fraction. The hybrid is unreliable for this condition; "
                      "check switch corrections or run the samples for real.")


def run_switch_split(recipe: ReactionRecipe, library: ReactionLibrary, scores: PerturbedScores, target: str,
                     standard_finals: np.ndarray, phases: Sequence[str], anchor_reps: int = 2,
                     anchor_runner: Optional[Callable] = None, hops: int = HOP_PHASES):
    """Detect gate families, run their anchors, and correct the target's per-sample finals. Serial path.

    standard_finals: (S,) the standard calibrated prediction of the target's final fraction per sample.
    anchor_runner(k, rep) -> trace (T, P): injectable for tests; defaults to rxn_ca.uq.run_anchor.
    Returns (corrected (S,), report: one dict per family).
    """
    from .hybrid import run_anchor

    phases = list(phases)
    ti = phases.index(target)
    if anchor_runner is None:
        def anchor_runner(k, rep):
            return run_anchor(recipe, library, scores, k, phases, rep)

    corrected = np.asarray(standard_finals, dtype=float).copy()
    report = []
    for fam in detect_gate_families(scores, library, target, hops=hops):
        entry = {"reaction": fam.reaction, "rxn_id": fam.rep, "temp": fam.temp, "n_members": len(fam.rxn_ids),
                 "fraction": round(fam.fraction, 4), "direct": fam.direct, "applied": False}
        sc = fam.switch_score(scores)
        ks = select_switch_anchors(sc)
        if not ks:
            report.append({**entry, "why": "on-group too small"})
            continue
        finals = [np.mean([anchor_runner(k, rep)[-1, ti] for rep in range(anchor_reps)]) for k in ks]
        entry.update(anchor_ks=ks, anchor_finals=[round(float(y), 4) for y in finals])
        fit = fit_switch_correction(sc[ks], finals, corrected[ks])
        if fit is None:
            report.append({**entry, "why": "anchors match the standard prediction"})
            continue
        corrected = apply_switch_correction(corrected, sc, fit)
        report.append({**entry, "applied": True, "shape": fit["shape"],
                       "loo": round(fit["loo"], 4), "loo_standard": round(fit["loo_standard"], 4)})
    return corrected, report

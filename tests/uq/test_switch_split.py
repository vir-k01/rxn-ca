import numpy as np
import pytest

from rxn_ca.phases import SolidPhaseSet
from rxn_ca.reactions import ReactionLibrary, ScoredReaction, ScoredReactionSet
from rxn_ca.uq import (PerturbedScores, apply_switch_correction, detect_gate_families, fit_switch_correction,
                       run_switch_split, select_switch_anchors, warn_anchor_gap)
from rxn_ca.uq.switches import EPS, N_SWITCH_ANCHORS

T = 1000
PHASES = ["BaO", "TiO2", "BaTiO3", "Ba2TiO4", "BaTi2O5"]
TARGET = "Ba2TiO4"
N = 40


@pytest.fixture(scope="module")
def library():
    phases = SolidPhaseSet(PHASES, volumes={"BaO": 25.0, "TiO2": 20.0, "BaTiO3": 45.0, "Ba2TiO4": 70.0,
                                            "BaTi2O5": 65.0},
                           densities={p: 5.0 for p in PHASES}, melting_points={p: 2000 for p in PHASES},
                           experimentally_observed={p: True for p in PHASES})
    rxns = [ScoredReaction({"BaO": 25.0, "TiO2": 20.0}, {"BaTiO3": 45.0}, 1.0),           # open
            ScoredReaction({"BaO": 25.0, "BaTiO3": 45.0}, {"Ba2TiO4": 70.0}, 0.0),        # gate, makes target
            ScoredReaction({"Ba2TiO4": 70.0, "TiO2": 20.0}, {"BaTiO3": 90.0}, 0.0),       # gate, eats target
            ScoredReaction({"TiO2": 40.0, "BaTiO3": 45.0}, {"BaTi2O5": 65.0}, 0.0)]       # gate, no target
    lib = ReactionLibrary(phases)
    lib.add_rxns_at_temp(ScoredReactionSet(rxns, phase_set=phases), T)
    return lib


def rid(library, reactants, products):
    rs = library.get_rxns_at_temp(T)
    return next(r for r in range(len(rs.reactions))
                if set(rs.get_rxn_by_id(r).products) == set(products)
                and set(rs.get_rxn_by_id(r).reactants) == set(reactants))


def base_scores(library, n=N):
    """Unperturbed scores for every sample; on-sets are painted on top by the tests."""
    rs = library.get_rxns_at_temp(T)
    s0 = np.array([[rs.get_rxn_by_id(r).competitiveness for r in range(len(rs.reactions))]], dtype=float)
    s = np.repeat(s0[None], n, 0)
    return PerturbedScores(np.zeros((n, s0.shape[1])), np.array([T]), s, s0)


def turn_on(scores, r, sample_ids, score=0.05):
    scores.s[list(sample_ids), 0, r] = score


def test_detection_filters_and_clusters(library):
    s = base_scores(library)
    makes = rid(library, ["BaO", "BaTiO3"], ["Ba2TiO4"])
    eats = rid(library, ["Ba2TiO4", "TiO2"], ["BaTiO3"])
    other = rid(library, ["TiO2", "BaTiO3"], ["BaTi2O5"])
    turn_on(s, makes, range(10))              # fraction 0.25, involves the target
    turn_on(s, eats, range(6))                # nested on-set: the same gate through a proxy
    turn_on(s, other, range(10))              # does not involve the target
    fams = detect_gate_families(s, library, TARGET, hops=0)   # strict: target-involving gates only
    assert len(fams) == 1
    assert set(fams[0].rxn_ids) == {makes, eats}
    assert fams[0].fraction == pytest.approx(0.25)
    assert TARGET in fams[0].reaction and fams[0].direct
    fams1 = detect_gate_families(s, library, TARGET)          # one hop: `other` is the same gate, already
    assert len(fams1) == 1 and set(fams1[0].rxn_ids) == {makes, eats}   # covered by the direct family
    assert fams1[0].direct


def test_detection_one_hop_catches_an_intermediate_gate(library):
    s = base_scores(library)
    other = rid(library, ["TiO2", "BaTiO3"], ["BaTi2O5"])
    turn_on(s, other, range(10))              # gate on an intermediate-former; the target appears nowhere
    assert detect_gate_families(s, library, TARGET, hops=0) == []
    fams = detect_gate_families(s, library, TARGET)
    assert len(fams) == 1 and fams[0].rxn_ids == [other] and not fams[0].direct


def test_detection_fraction_window(library):
    s = base_scores(library)
    makes = rid(library, ["BaO", "BaTiO3"], ["Ba2TiO4"])
    turn_on(s, makes, range(30))              # 0.75 of samples: a majority flip, not a minority branch
    assert detect_gate_families(s, library, TARGET) == []
    s2 = base_scores(library)
    turn_on(s2, makes, [0])                   # 0.025: below the floor
    assert detect_gate_families(s2, library, TARGET) == []


def test_select_switch_anchors():
    sc = np.zeros(N)
    sc[:20] = np.linspace(0.01, 0.2, 20)
    ks = select_switch_anchors(sc)
    assert len(ks) == N_SWITCH_ANCHORS and len(set(ks)) == len(ks)
    assert all(sc[k] > EPS for k in ks)
    assert max(sc[ks]) > 3 * min(sc[ks])      # anchors span the on-group, not one corner
    sc_small = np.zeros(N)
    sc_small[:N_SWITCH_ANCHORS + 1] = 0.1     # on-group too small to fit and hold out
    assert select_switch_anchors(sc_small) == []


def test_fit_rejects_when_anchors_match_the_standard():
    sc, y = np.array([0.01, 0.05, 0.1, 0.15, 0.2]), np.array([0.6, 0.5, 0.35, 0.2, 0.1])
    assert fit_switch_correction(sc, y, y + 0.02) is None


def test_fit_rejects_incoherent_anchors():
    sc = np.array([0.01, 0.05, 0.1, 0.15, 0.2])
    y = np.array([0.2, 0.8, 0.1, 0.9, 0.15])  # far from the standard, but no shape survives leave-one-out
    assert fit_switch_correction(sc, y, np.full(5, 0.5)) is None


def test_fit_step_and_trend():
    sc = np.array([0.01, 0.05, 0.1, 0.15, 0.2])
    step = fit_switch_correction(sc, np.array([0.70, 0.72, 0.71, 0.69, 0.70]), np.full(5, 0.2))
    assert step["shape"] == "const"
    trend = fit_switch_correction(sc, np.array([0.60, 0.50, 0.35, 0.20, 0.10]), np.full(5, 0.6))
    assert trend["shape"] == "trend"
    assert trend["loo"] < trend["loo_standard"]


def test_apply_blends_and_leaves_off_samples():
    fit = {"shape": "trend", "anchor_scores": [0.05, 0.1, 0.2], "anchor_finals": [0.5, 0.3, 0.1]}
    standard = np.full(5, 0.6)
    sc = np.array([0.0, 0.1, 0.4, 0.025, 0.05])
    out = apply_switch_correction(standard, sc, fit)
    assert out[0] == 0.6                                   # off: untouched
    assert out[1] == pytest.approx(0.3)                    # on the anchor
    assert out[2] == pytest.approx(0.1)                    # beyond the last anchor: flat
    assert out[3] == pytest.approx(0.5 * 0.6 + 0.5 * 0.5)  # halfway below the first anchor: blended
    assert out[4] == pytest.approx(0.5)
    const = apply_switch_correction(standard, sc, {"shape": "const", "anchor_scores": [0.05, 0.1, 0.2],
                                                   "anchor_finals": [0.5, 0.3, 0.1]})
    assert const[1] == const[2] == pytest.approx(0.3)      # one level everywhere on


def test_run_switch_split_end_to_end(library):
    s = base_scores(library)
    makes = rid(library, ["BaO", "BaTiO3"], ["Ba2TiO4"])
    on = list(range(12))
    turn_on(s, makes, on, score=0.05)
    s.s[on, 0, makes] = np.linspace(0.02, 0.2, len(on))    # a spread for the anchors to sample
    ti = PHASES.index(TARGET)

    def runner(k, rep):                                     # the truth: the gate opens a branch at 0.7
        trace = np.zeros((2, len(PHASES)))
        trace[-1, ti] = 0.7 if k in on else 0.2
        return trace

    standard = np.full(N, 0.2)
    corrected, report = run_switch_split(None, library, s, TARGET, standard, PHASES, anchor_reps=2,
                                         anchor_runner=runner)
    assert len(report) == 1 and report[0]["applied"]
    assert np.allclose(corrected[12:], 0.2)
    assert corrected[np.argmax(s.s[:, 0, makes])] == pytest.approx(0.7, abs=0.05)
    assert corrected[on].mean() > 0.5


def test_run_switch_split_keeps_a_correct_standard(library):
    s = base_scores(library)
    makes = rid(library, ["BaO", "BaTiO3"], ["Ba2TiO4"])
    on = list(range(12))
    turn_on(s, makes, on, score=0.05)
    s.s[on, 0, makes] = np.linspace(0.02, 0.2, len(on))
    ti = PHASES.index(TARGET)
    standard = np.full(N, 0.2)
    standard[on] = 0.7                                      # the hybrid already follows the branch

    def runner(k, rep):
        trace = np.zeros((2, len(PHASES)))
        trace[-1, ti] = 0.7 if k in on else 0.2
        return trace

    corrected, report = run_switch_split(None, library, s, TARGET, standard, PHASES, anchor_runner=runner)
    assert np.array_equal(corrected, standard)
    assert len(report) == 1 and not report[0]["applied"]


def test_warn_anchor_gap():
    with pytest.warns(UserWarning, match="misses its own anchors"):
        warn_anchor_gap(0.3)
    import warnings as w
    with w.catch_warnings():
        w.simplefilter("error")
        warn_anchor_gap(0.1)

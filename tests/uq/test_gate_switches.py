import numpy as np
import pytest

from rxn_ca.phases import SolidPhaseSet
from rxn_ca.reactions import ReactionLibrary, ScoredReaction, ScoredReactionSet
from rxn_ca.uq import PerturbedScores, gate_switches

T = 1000
PHASES = ["BaO", "TiO2", "BaTiO3", "Ba2TiO4"]


@pytest.fixture(scope="module")
def library():
    phases = SolidPhaseSet(PHASES, volumes={"BaO": 25.0, "TiO2": 20.0, "BaTiO3": 45.0, "Ba2TiO4": 70.0},
                           densities={p: 5.0 for p in PHASES}, melting_points={p: 2000 for p in PHASES},
                           experimentally_observed={p: True for p in PHASES})
    rxns = [ScoredReaction({"BaO": 25.0, "TiO2": 20.0}, {"BaTiO3": 45.0}, 1.0),
            ScoredReaction({"BaO": 25.0, "BaTiO3": 45.0}, {"Ba2TiO4": 70.0}, 0.0)]
    lib = ReactionLibrary(phases)
    lib.add_rxns_at_temp(ScoredReactionSet(rxns, phase_set=phases), T)
    return lib


def gated_id(library):
    rs = library.get_rxns_at_temp(T)
    return next(r for r in range(len(rs.reactions)) if "Ba2TiO4" in rs.get_rxn_by_id(r).products)


def scores_with(library, on_score, n_on, n=10):
    rs = library.get_rxns_at_temp(T)
    s0 = np.array([[rs.get_rxn_by_id(r).competitiveness for r in range(len(rs.reactions))]])
    s = np.repeat(s0[None], n, 0)
    s[:n_on, 0, gated_id(library)] = on_score
    return PerturbedScores(np.zeros((n, s0.shape[1])), np.array([T]), s, s0)


def baseline(bao, batio3):
    row = [bao, 0.2, batio3, 0.0]
    return np.array([row, row])           # initial state + one sweep


def test_flags_a_zero_score_reaction_that_samples_turn_on(library):
    sw = gate_switches(scores_with(library, 0.5, 4), library, baseline(0.3, 0.5), np.array([T]), PHASES)
    assert [h["rxn_id"] for h in sw] == [gated_id(library)]
    assert sw[0]["temps"] == [T] and sw[0]["fraction"] == pytest.approx(0.4)
    assert "Ba2TiO4" in sw[0]["reaction"]


@pytest.mark.parametrize("on_score, n_on, bao", [
    (0.5, 0, 0.3),       # no sample turns it on
    (0.5, 4, 0.0),       # a solid reactant is absent from the baseline
    (1e-4, 4, 0.3),      # turned on, but too weakly to matter
])
def test_no_flag(library, on_score, n_on, bao):
    assert gate_switches(scores_with(library, on_score, n_on), library, baseline(bao, 0.5), np.array([T]),
                         PHASES) == []

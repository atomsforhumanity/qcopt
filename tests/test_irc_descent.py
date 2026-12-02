"""IRCs from g-xTB transition states whose uphill branch made no descent (qcopt 0.2.0).

Two transition states of the channels paper's search (g-xTB 2.0.1 through axtb, SCF accuracy
0.01, every SCF from the method's own start), each converged to 1e-3 eV/Angstrom with a soft
imaginary mode. In qcopt 0.2.0 one branch of each IRC never went below the transition state:

- RXN_0000144589 (37i cm^-1) at a strict end criterion (1e-4 eV/Angstrom): every first step
  along the mode rose with the gradient along it, down to a sixteenth of the step ("no descent
  from the transition state").
- RXN_0000008240 (67i cm^-1) at 1e-2 eV/Angstrom: the first step rose, but its gradient was
  already below gmax, so the branch ended above the transition state ("did not go downhill
  from the transition state").

The IRC now refines such a transition state and runs once more from there.
"""

from pathlib import Path

import numpy as np
import pytest
from qcdata import Structure
from qcref import constants as c

import qcopt

axtb = pytest.importorskip("axtb")
pytestmark = pytest.mark.axtb

DATA = Path(__file__).parent / "data"
EV_A = float(c.EV_TO_HARTREE) / float(
    c.ANGSTROM_TO_BOHR
)  # 1 eV/Angstrom in Hartree/bohr
G = {"program": "gxtb"}


def _gxtb(structure: Structure) -> qcopt.FunctionEvaluator:
    numbers = [int(z) for z in structure.atomic_numbers]

    def calc(x):
        return axtb.Calculator("gxtb-v2.0.1", numbers, x, accuracy=0.01, guess="fresh")

    def point(x):
        r = calc(x).singlepoint(x, gradient=True)
        return float(r["energy"]), np.asarray(r["gradient"], dtype=float)

    def hessian(x):
        return np.asarray(calc(x).hessian(x, vibrations=False)["hessian"], dtype=float)

    return qcopt.FunctionEvaluator(point, hessian, name="gxtb")


def _check(out, ts: Structure, kind: str) -> None:
    # Both branches went downhill. At the strict criterion a branch may still stop where
    # even a sixteenth of a step passes the valley floor ("energy rose"), as it does from
    # transition states that need no refinement; its end is minimized afterwards.
    ends = out.results.extras["branch_end"].values()
    assert out.success or all(
        e.startswith("converged") or e in ("energy rose", "stalled") for e in ends
    ), out.traceback
    assert "transition state" not in (out.traceback or "")
    polish = out.results.extras["ts_polish"]
    assert kind in polish["first_error"]
    assert polish["converged"] and polish["steps"] <= 5
    assert (
        abs(polish["energy_change"]) * float(c.HARTREE_TO_KCAL_PER_MOL) < 1e-3
    )  # same saddle
    frames = out.results.frames
    k = out.results.ts_index
    e_ts = frames[k].results.energy
    assert frames[0].results.energy < e_ts and frames[-1].results.energy < e_ts
    moved = np.abs(frames[k].structure.geometry - ts.geometry).max()
    assert moved < 0.05 * float(c.ANGSTROM_TO_BOHR)


def test_strict_irc_from_a_soft_ts_descends_on_both_sides():
    ts = Structure.open(DATA / "gxtb_soft_ts_rxn_0000144589.xyz")
    out = qcopt.irc(
        ts,
        G,
        hessian=True,
        evaluator=_gxtb(ts),
        gmax=1e-4 * EV_A,
        flat_energy=1e-12,
        max_steps=3000,
    )
    _check(out, ts, "no descent from the transition state")


def test_irc_whose_first_step_is_already_flat_descends_on_both_sides():
    ts = Structure.open(DATA / "gxtb_soft_ts_rxn_0000008240.xyz")
    out = qcopt.irc(
        ts, G, hessian=True, evaluator=_gxtb(ts), gmax=1e-2 * EV_A, max_steps=3000
    )
    _check(out, ts, "did not go downhill from the transition state")

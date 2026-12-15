"""Benchmark transition-state optimizers on one structure with counted gradients.

Every optimizer gets the same counted calculator (a session of one qccompute program
in this process: axtb at 1 thread by default), the same exact starting Hessian, and
the same convergence threshold on the largest atomic force. The result is checked
with a fresh analytic Hessian from the same program.

usage: ts_bench.py OPTIMIZER XYZ OUT.json [--task ts|min] [--method gxtb-v2.0.1]
       [--fmax-ev 0.001] [--maxiter 1000]
       [--program linus --model '{"method": "b3lyp-d3bj", "basis": "def2-svp"}'
        --program-keywords '{}' --threads 8]
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"  # before numpy: one BLAS thread, as each run gets one core

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")

from qccompute.program import find_program  # noqa: E402
from qcdata import ProgramInput, Structure  # noqa: E402
from qcref import constants as c  # noqa: E402

BOHR = float(c.BOHR_TO_ANGSTROM)
EV = float(c.HARTREE_TO_EV)


class Counted:
    """A program's session with counts and timings of every gradient, Hessian and
    energy-only call.

    The program is any qccompute program that offers sessions (``find_program(name)
    .open_session(inp)``). axtb (the default) gets the keywords of the g-xTB rounds:
    ``threads``, ``freq.analysis: off`` and ``accuracy_scale``; any other program gets
    ``threads`` and the given keywords.
    """

    def __init__(
        self,
        method: str,
        symbols: list[str],
        pos_bohr: np.ndarray,
        charge: int = 0,
        mult: int = 1,
        accuracy: float | None = None,
        program: str = "axtb",
        model: dict | None = None,
        keywords: dict | None = None,
        threads: int = 1,
    ):
        self.symbols = symbols
        kw: dict = {"threads": threads}
        if program == "axtb":
            kw["freq"] = {"analysis": "off"}
            if accuracy is not None:
                kw["accuracy_scale"] = accuracy
        kw.update(keywords or {})
        structure = Structure(
            symbols=symbols, geometry=pos_bohr, charge=charge, multiplicity=mult
        )
        prog = find_program(program)
        if prog is None:
            raise RuntimeError(f"no qccompute program {program!r} is installed")
        # one session per run: each SCF starts from the previous geometry's, as the
        # program does for any caller that keeps its session
        self.session = prog.open_session(
            ProgramInput(
                program=program,
                calctype="gradient",
                structure=structure,
                model=model or {"method": method},
                keywords=kw,
            )
        )
        self.threads_used: set[int] = set()  # execution.threads of every result
        self.n_grad = 0
        self.n_hess = 0
        self.t_grad = 0.0
        self.t_hess = 0.0
        self.n_energy = 0  # energies alone (OptKing's line searches ask for them)
        self.t_energy = 0.0

    def gradient(self, pos_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        t = time.perf_counter()
        r = self._compute(pos_bohr, "gradient")
        self.t_grad += time.perf_counter() - t
        self.n_grad += 1
        return float(r.energy), np.asarray(r.gradient, dtype=float).reshape(-1, 3)

    def energy(self, pos_bohr: np.ndarray) -> float:
        t = time.perf_counter()
        r = self._compute(pos_bohr, "energy")
        self.t_energy += time.perf_counter() - t
        self.n_energy += 1
        return float(r.energy)

    def hessian(self, pos_bohr: np.ndarray) -> np.ndarray:
        t = time.perf_counter()
        r = self._compute(pos_bohr, "hessian")
        self.t_hess += time.perf_counter() - t
        self.n_hess += 1
        return np.asarray(r.hessian, dtype=float)

    def _compute(self, pos_bohr: np.ndarray, calctype: str):
        x = np.asarray(pos_bohr, dtype=float).reshape(-1, 3)
        frame = self.session.compute(x, calctype)
        threads = getattr(getattr(frame, "execution", None), "threads", None)
        if threads is not None:
            self.threads_used.add(int(threads))
        return frame.results


def counted(a: argparse.Namespace, sym: list[str], x: np.ndarray) -> Counted:
    """The counted calculator of the command line's program, model and keywords."""
    return Counted(
        a.method,
        sym,
        x,
        accuracy=a.accuracy,
        program=a.program,
        model=json.loads(a.model) if a.model else None,
        keywords=json.loads(a.program_keywords),
        threads=a.threads,
    )


def read_xyz(path: str) -> tuple[list[str], np.ndarray]:
    lines = open(path).read().splitlines()
    n = int(lines[0])
    sym, pos = [], []
    for line in lines[2 : 2 + n]:
        f = line.split()
        sym.append(f[0])
        pos.append([float(v) for v in f[1:4]])
    return sym, np.array(pos) / BOHR


# ---------------------------------------------------------------- optimizers


COUNTED = "axtb-counted"


def qcopt_compute(calc: Counted, sym, x, calctype, keywords, hessian=True, given=None):
    """One ``qcopt.compute`` on the counted calculator, registered as a program.

    The calculator runs in this process (a ``FunctionProgram``), so its counts and
    timings are qcopt's gradients and Hessians. A failed calculation returns its
    output (``ProgramError.output``).
    """
    from qccompute.program import FunctionProgram, register_program, unregister_program
    from qcdata import ProgramError, ProgramInput, Structure

    import qcopt

    register_program(
        FunctionProgram(COUNTED, calc.gradient, calc.hessian if hessian else None)
    )
    try:
        subprograms = [{"program": COUNTED, "calctype": "gradient"}]
        if hessian:
            subprograms.append({"program": COUNTED, "calctype": "hessian"})
        inp = ProgramInput(
            program="qcopt",
            calctype=calctype,
            structure=Structure(symbols=sym, geometry=x),
            keywords=keywords,
            subprograms=subprograms,
            **({} if given is None else {"given": given}),
        )
        try:
            return qcopt.compute(inp)
        except ProgramError as exc:
            if exc.output is None:
                raise
            return exc.output
    finally:
        unregister_program(COUNTED)


def run_qcopt(calc: Counted, sym, x0, task, gmax, maxiter, extra):
    extra = dict(extra)
    use_h = not extra.pop("no_hessian", False)
    if task == "irc":
        out = qcopt_compute(calc, sym, x0, "irc", extra, hessian=use_h)
        frames = [f.structure.geometry for f in out.results.frames]
        return bool(out.success), frames, len(frames), out.traceback
    conv = {"max_iter": maxiter, "g_tol": gmax, **extra.pop("convergence", {})}
    calctype = "transition_state" if task == "ts" else "optimization"
    out = qcopt_compute(
        calc, sym, x0, calctype, {"convergence": conv, **extra}, hessian=use_h
    )
    return (
        bool(out.record["converged"]),
        out.results.final_structure.geometry,
        len(out.results.frames) - 1,
        out.traceback,
    )


def run_sella(calc: Counted, sym, x0, task, gmax, maxiter, extra):
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.io import Trajectory
    from sella import IRC, Sella

    class AseAxtb(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            e, g = calc.gradient(self.atoms.positions / BOHR)
            self.results = {"energy": e * EV, "forces": -g * EV / BOHR}

    extra = dict(extra)
    use_h = not extra.pop("no_hessian", False)

    def hess(a):
        return calc.hessian(a.positions / BOHR) * EV / BOHR**2

    if task == "irc":
        frames = []
        for direction in ("reverse", "forward"):
            atoms = Atoms(sym, positions=x0 * BOHR)
            atoms.calc = AseAxtb()
            with tempfile.TemporaryDirectory() as d:
                traj = os.path.join(d, "irc.traj")
                kw = {
                    "keep_going": True,
                    **{k: v for k, v in extra.items() if k not in ("fmax", "steps")},
                }
                if use_h:
                    kw["hessian_function"] = hess
                opt = IRC(atoms, logfile=None, trajectory=traj, **kw)
                try:
                    opt.run(
                        fmax=extra.get("fmax", 0.1),
                        steps=extra.get("steps", 1000),
                        direction=direction,
                    )
                except Exception as exc:
                    return False, None, None, f"{type(exc).__name__}: {exc}"
                branch = [a.positions / BOHR for a in Trajectory(traj)]
            frames += list(reversed(branch)) if direction == "reverse" else branch
        return True, frames, len(frames), None

    atoms = Atoms(sym, positions=x0 * BOHR)
    atoms.calc = AseAxtb()
    opt = Sella(
        atoms,
        order=1 if task == "ts" else 0,
        internal=bool(extra.get("internal", False)),
        hessian_function=hess if use_h else None,
        logfile=None,
    )
    fmax = gmax * EV / BOHR
    conv = bool(opt.run(fmax=fmax, steps=maxiter))
    return conv, atoms.positions / BOHR, opt.nsteps, None


def run_geometric(calc: Counted, sym, x0, task, gmax, maxiter, extra):
    import logging

    import geometric.engine
    import geometric.molecule
    import geometric.optimize

    logging.getLogger("geometric").setLevel(logging.ERROR)
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("geometric"):
            logging.getLogger(name).disabled = True

    class Eng(geometric.engine.Engine):
        def calc_new(self, coords, dirname):
            e, g = calc.gradient(np.asarray(coords).reshape(-1, 3))
            return {"energy": e, "gradient": g.ravel()}

    mol = geometric.molecule.Molecule()
    mol.elem = list(sym)
    mol.xyzs = [x0 * BOHR]
    mol.build_topology()  # geomeTRIC's IRC asks for the molecule's fragments
    use_h = not extra.get("no_hessian", False)
    with tempfile.TemporaryDirectory() as d:
        kw = {}
        if use_h:
            hfile = os.path.join(d, "hessian.txt")
            np.savetxt(hfile, calc.hessian(x0))
            kw["hessian"] = f"file:{hfile}"
        if task == "irc":
            kw["irc"] = True
        else:
            kw.update(
                transition=(task == "ts"),
                convergence_gmax=gmax,
                convergence_grms=1.0,
                convergence_energy=1.0,
                convergence_drms=1.0,
                convergence_dmax=1.0,
            )
        try:
            m = geometric.optimize.run_optimizer(
                customengine=Eng(mol),
                check=1,
                input=os.path.join(d, "x"),
                coordsys=extra.get("coordsys", "tric"),
                maxiter=maxiter,
                **kw,
            )
            if task == "irc":
                frames = [np.asarray(xyz) / BOHR for xyz in m.xyzs]
                return True, frames, len(frames), None
            x = np.asarray(m.xyzs[-1]) / BOHR
            return True, x, len(m.xyzs) - 1, None
        except Exception as exc:  # geomeTRIC raises when it does not converge
            return False, None, None, f"{type(exc).__name__}: {exc}"


def bonds(sym, x):
    from qcref import periodic_table as pt

    r = np.array([float(getattr(pt, e.capitalize()).cov_radius) for e in sym])
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    adj = d < 1.25 * (r[:, None] + r[None])
    np.fill_diagonal(adj, False)
    return adj


def irc_check(a, sym, frames):
    """Minimize both IRC ends (qcopt, exact Hessian) and compare their bonds."""
    out = {"n_frames": len(frames)}
    ends = []
    for x in (frames[0], frames[-1]):
        c2 = counted(a, sym, x)
        # the same end minimization for every optimizer and round: Cartesian, exact
        # Hessians, frequencies checked
        kw = dict(
            coordinate_system="cartesian",
            freq={"check": True},
            convergence={"max_iter": 2000},
        )
        m = qcopt_compute(c2, sym, x, "optimization", kw)
        record = m.record
        ends.append(m.results.final_structure.geometry)
        out["end_min_grads"] = out.get("end_min_grads", 0) + c2.n_grad
        out["end_min_hess"] = out.get("end_min_hess", 0) + c2.n_hess
        out["end_min_seconds"] = out.get("end_min_seconds", 0.0) + c2.t_grad + c2.t_hess
        out.setdefault("end_n_imaginary", []).append(record.get("n_imaginary"))
        out.setdefault("end_energy", []).append(float(m.results.final_energy))
        out.setdefault("end_drop_kcal", []).append(
            float(
                (counted(a, sym, x).gradient(x)[0] - m.results.final_energy)
                * 627.5094740631
            )
        )
    graphs = [bonds(sym, e) for e in ends]
    raw = [bonds(sym, np.asarray(f)) for f in (frames[0], frames[-1])]
    out["ends_changed_on_minimization"] = [
        bool((g != r).any()) for g, r in zip(graphs, raw, strict=False)
    ]
    if a.reactant and a.product:
        import networkx as nx

        def graph(symbols, adj):
            g = nx.Graph()
            for i, e in enumerate(symbols):
                g.add_node(i, element=e)
            g.add_edges_from(zip(*np.nonzero(np.triu(adj)), strict=False))
            return g

        def same(g1, g2):
            return nx.is_isomorphic(
                g1, g2, node_match=lambda u, v: u["element"] == v["element"]
            )

        rs, rx = read_xyz(a.reactant)
        ps, px = read_xyz(a.product)
        gr, gp = graph(rs, bonds(rs, rx)), graph(ps, bonds(ps, px))
        ge = [graph(sym, g) for g in graphs]
        out["ends_match"] = [same(g, gr) or same(g, gp) for g in ge]
        out["connects"] = bool(
            (same(ge[0], gr) and same(ge[1], gp))
            or (same(ge[0], gp) and same(ge[1], gr))
        )
    out["ends"] = [np.asarray(e).tolist() for e in ends]
    return out


def run_optking(calc: Counted, sym, x0, task, gmax, maxiter, extra):
    """OptKing's own driver (optimize.optimize) with a computer that calls axtb.

    Its step-by-step CustomHelper breaks when OptKing rebuilds its coordinates
    (the Hessian keeps the old size), so the full driver is used.
    """
    import logging

    from optking import molsys as ok_molsys
    from optking.compute_wrappers import UserComputer
    from optking.optimize import optimize as ok_optimize
    from optking.optwrapper import initialize_options

    logging.getLogger("optking").setLevel(logging.CRITICAL)
    extra = dict(extra)
    use_h = not extra.pop("no_hessian", False)

    class AxtbComputer(UserComputer):
        def _compute(self, driver):
            g = np.asarray(self.molecule["geometry"], dtype=float).reshape(-1, 3)
            if driver == "energy":  # its line searches: the energy alone
                self.external_energy = calc.energy(g)
                return super()._compute(driver)
            e, grad = calc.gradient(g)
            self.external_energy = e
            self.external_gradient = grad.ravel()
            if driver == "hessian":
                self.external_hessian = calc.hessian(g)
            return super()._compute(driver)

    mol = {
        "symbols": list(sym),
        "geometry": np.asarray(x0).ravel().tolist(),
        "fix_com": True,
        "fix_orientation": True,
    }
    initialize_options(
        {
            "opt_type": "TS" if task == "ts" else "MIN",
            "geom_maxiter": maxiter,
            "max_force_g_convergence": gmax,  # on internal-coordinate forces
            "full_hess_every": 0 if use_h else -1,
            **extra,
        },
        silent=True,
    )
    molsys = ok_molsys.Molsys.from_schema(mol)
    computer = AxtbComputer(
        dict(mol), {"method": "gxtb", "basis": "none"}, {}, "axtb", {}, 1
    )
    out = ok_optimize(molsys, computer)
    ok = bool(out.get("success", False))
    traj = out.get("trajectory") or []
    if not traj:
        return False, None, None, str(out.get("error"))
    x = np.asarray(traj[-1]["molecule"]["geometry"], dtype=float).reshape(-1, 3)
    err = None if ok else str(out.get("error"))
    return ok, x, len(traj), err


class TimeLimit(BaseException):
    """Raised by the time-limit alarm (a BaseException: optimizers catch Exception)."""


def _time_up(signum, frame):
    raise TimeLimit


RUNNERS = {
    "qcopt": run_qcopt,
    "sella": run_sella,
    "geometric": run_geometric,
    "optking": run_optking,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("optimizer", choices=sorted(RUNNERS))
    p.add_argument("xyz")
    p.add_argument("out")
    p.add_argument("--task", default="ts", choices=["ts", "min", "irc"])
    p.add_argument("--reactant")
    p.add_argument("--product")
    p.add_argument("--method", default="gxtb-v2.0.1")
    p.add_argument("--fmax-ev", type=float, default=0.001)
    p.add_argument(
        "--accuracy",
        type=float,
        default=0.01,
        help="axtb SCF accuracy, passed explicitly (its default, 1.0, leaves ~1e-5 "
        "Eh/bohr of gradient noise, the size of the 0.001 eV/A threshold)",
    )
    p.add_argument(
        "--program",
        default="axtb",
        help="qccompute program of the gradients and Hessians (it must offer sessions)",
    )
    p.add_argument(
        "--model",
        default="",
        help='JSON model of the program (default: {"method": METHOD})',
    )
    p.add_argument(
        "--program-keywords",
        default="{}",
        help="JSON keywords of the program, added to threads (and for axtb to "
        "freq.analysis off and accuracy_scale)",
    )
    p.add_argument(
        "--threads", type=int, default=1, help="the program's threads keyword"
    )
    p.add_argument("--maxiter", type=int, default=1000)
    p.add_argument("--extra", default="{}", help="JSON of optimizer-specific options")
    p.add_argument(
        "--time-limit",
        type=float,
        default=0.0,
        help="stop the optimizer after this many seconds (0: no limit); the run is "
        "recorded as failed, with the gradients and Hessians it used",
    )
    a = p.parse_args()
    extra = json.loads(a.extra)
    sym, x0 = read_xyz(a.xyz)
    gmax = a.fmax_ev / EV * BOHR
    calc = counted(a, sym, x0)
    rec = {
        "optimizer": a.optimizer,
        "xyz": a.xyz,
        "task": a.task,
        "method": a.method,
        "fmax_ev": a.fmax_ev,
        "accuracy": a.accuracy,
        "n_atoms": len(sym),
        "extra": extra,
    }
    if a.program != "axtb":  # the g-xTB rounds' records stay as they were
        rec.update(
            program=a.program,
            model=json.loads(a.model) if a.model else {"method": a.method},
            program_keywords=json.loads(a.program_keywords),
            threads=a.threads,
        )
    # import the optimizer before timing it
    if a.optimizer == "qcopt":
        import qccompute  # noqa: F401
        import qcdata  # noqa: F401

        import qcopt  # noqa: F401
    elif a.optimizer == "sella":
        import ase  # noqa: F401
        import sella  # noqa: F401
    elif a.optimizer == "optking":
        import optking  # noqa: F401
    else:
        import geometric.optimize  # noqa: F401
    if a.time_limit > 0:
        signal.signal(signal.SIGALRM, _time_up)
        signal.setitimer(signal.ITIMER_REAL, a.time_limit)
    t0 = time.perf_counter()
    try:
        conv, x, nsteps, err = RUNNERS[a.optimizer](
            calc, sym, x0, a.task, gmax, a.maxiter, extra
        )
    except TimeLimit:
        conv, x, nsteps, err = False, None, None, f"time limit ({a.time_limit:.0f} s)"
    except Exception as exc:
        conv, x, nsteps, err = (
            False,
            None,
            None,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )
    wall = time.perf_counter() - t0
    signal.setitimer(signal.ITIMER_REAL, 0)
    rec.update(
        converged=conv,
        steps=nsteps,
        error=err,
        wall=wall,
        n_grad=calc.n_grad,
        n_hess=calc.n_hess,
        t_grad=calc.t_grad,
        t_hess=calc.t_hess,
        t_optimizer=wall - calc.t_grad - calc.t_hess - calc.t_energy,
        n_energy=calc.n_energy,
        t_energy=calc.t_energy,
    )
    if a.program != "axtb":
        rec["threads_used"] = sorted(calc.threads_used)
    if x is not None and a.task == "irc":
        rec.update(irc_check(a, sym, x))
    elif x is not None:
        from qcopt.vibrations import frequencies

        check = counted(a, sym, x)
        rec.update(geometry=np.asarray(x).tolist(), symbols=sym)
        try:
            e, g = check.gradient(x)
            rec.update(energy=e, gmax_final=float(np.sqrt((g * g).sum(1)).max()))
            h = check.hessian(x)
            f = frequencies(h, sym, x)
            rec.update(
                n_imaginary=f.n_imaginary(10.0),
                lowest_cm=[float(v) for v in f.wavenumbers[:3]],
            )
        except Exception as exc:  # the result's structure cannot be checked
            rec.update(check_error=f"{type(exc).__name__}: {exc}")
    json.dump(rec, open(a.out, "w"))


if __name__ == "__main__":
    sys.exit(main())

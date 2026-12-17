"""Restart qcopt on grid linus:5 from the structures it converged on linus's default grid.

  python restart_test.py RECORDS_DIR out.jsonl [threads]

For each converged qcopt record of dft_ts.jsonl and dft_min.jsonl: the same calculation again from
the final structure, with gradients on linus:5 (a transition-state search takes its Hessian on the
default grid). Written: gradients used, converged or not, and the energy on linus:5 before and after.
"""

import json
import sys

import numpy as np
from qcdata import ProgramInput, Structure

import qcopt

records, out, threads = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]) if len(sys.argv) > 3 else 2,
)
model = {"method": "b3lyp-d3bj", "basis": "def2-svp"}
start_e = {
    (r["task"], r["reaction"], r["structure"]): r["E linus:5"]
    for r in map(json.loads, open("grid_test.jsonl"))
}
done = set()
try:
    done = {
        (r["task"], r["reaction"], r["structure"]) for r in map(json.loads, open(out))
    }
except FileNotFoundError:
    pass
with open(out, "a") as fh:
    for name in ("dft_min", "dft_ts"):
        for line in open(f"{records}/{name}.jsonl"):
            r = json.loads(line)
            key = (r["task"], r["reaction"], r["structure"])
            if r["optimizer"] != "qcopt" or not r["converged"] or key in done:
                continue
            ts = r["task"] == "ts"
            subprograms = [
                {
                    "program": "linus",
                    "calctype": "gradient",
                    "model": model,
                    "keywords": {"threads": threads, "grid": "linus:5"},
                }
            ]
            if ts:
                subprograms.append(
                    {
                        "program": "linus",
                        "calctype": "hessian",
                        "model": model,
                        "keywords": {"threads": threads},
                    }
                )
            row = {
                "task": r["task"],
                "reaction": r["reaction"],
                "structure": r["structure"],
                "n_atoms": r["n_atoms"],
            }
            try:
                result = qcopt.compute(
                    ProgramInput(
                        program="qcopt",
                        calctype="transition_state" if ts else "optimization",
                        structure=Structure(
                            symbols=r["symbols"],
                            geometry=np.array(r["geometry"]),
                            charge=0,
                            multiplicity=1,
                        ),
                        subprograms=subprograms,
                    )
                )
                final = result.results.frames[-1]
                x0, x1 = np.array(r["geometry"]), np.array(final.structure.geometry)
                row.update(
                    converged=bool(result.success),
                    n_grad=result.record["n_gradients"],
                    e_start=start_e[key],
                    e_end=float(final.results.energy),
                    max_move_bohr=float(np.linalg.norm(x1 - x0, axis=1).max()),
                )
            except Exception as exc:  # recorded, not hidden
                row.update(
                    converged=False, error=f"{type(exc).__name__}: {str(exc)[:300]}"
                )
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(row, flush=True)

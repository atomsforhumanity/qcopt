"""Gradient at the structures qcopt converged with linus's default grid, recomputed on finer grids.

  python grid_test.py RECORDS_DIR out.jsonl [threads]

RECORDS_DIR holds dft_ts.jsonl and dft_min.jsonl of the post's supporting pages. For each qcopt
record the B3LYP-D3(BJ)/def2-SVP gradient is computed at the final structure with grid linus:3,
linus:4 and linus:5; the largest per-atom gradient norm (qcopt's convergence measure) is written.
"""

import json
import sys

import numpy as np
from qccompute import compute
from qcdata import ProgramInput, Structure

records, out, threads = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]) if len(sys.argv) > 3 else 2,
)
done = set()
try:
    done = {
        (r["task"], r["reaction"], r["structure"]) for r in map(json.loads, open(out))
    }
except FileNotFoundError:
    pass
with open(out, "a") as fh:
    for name in ("dft_ts", "dft_min"):
        for line in open(f"{records}/{name}.jsonl"):
            r = json.loads(line)
            key = (r["task"], r["reaction"], r["structure"])
            if r["optimizer"] != "qcopt" or not r["converged"] or key in done:
                continue
            structure = Structure(
                symbols=r["symbols"],
                geometry=np.array(r["geometry"]),
                charge=0,
                multiplicity=1,
            )
            row = {
                "task": r["task"],
                "reaction": r["reaction"],
                "structure": r["structure"],
                "n_atoms": r["n_atoms"],
                "gmax_record": r["gmax_final"],
            }
            for grid in ("linus:3", "linus:4", "linus:5"):
                result = compute(
                    ProgramInput(
                        program="linus",
                        calctype="gradient",
                        structure=structure,
                        model={"method": "b3lyp-d3bj", "basis": "def2-svp"},
                        keywords={"threads": threads, "grid": grid},
                    )
                )
                g = np.array(result.results.gradient).reshape(-1, 3)
                row[grid] = float(np.linalg.norm(g, axis=1).max())
                row["E " + grid] = float(result.results.energy)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                row["task"],
                row["reaction"],
                row["structure"],
                *(
                    f"{row[k]:.2e}"
                    for k in ("gmax_record", "linus:3", "linus:4", "linus:5")
                ),
                flush=True,
            )

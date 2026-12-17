# Benchmarks

Scripts that compare qcopt with Sella, geomeTRIC and OptKing on the same gradients (axtb,
in-process, one thread per run). They need their own environment:

```sh
cd benchmarks
uv venv -p 3.12 .venv
VIRTUAL_ENV=.venv uv pip install --prerelease=allow -e .. "axtb>=0.2" sella==2.6.0 ase==3.29.0 geometric==1.1.1 networkx
VIRTUAL_ENV=.venv uv pip install "optking @ git+https://github.com/psi-rking/optking.git@0.5.0"
```

axtb runs at SCF accuracy 0.01 (`--accuracy`, passed explicitly): at axtb's default (1.0) g-xTB
gradients carry ~1e-5 Eh/bohr of noise, the size of the 0.001 eV/A convergence threshold. Rounds
before 2026-11-06 evening ran at the default.

Pin BLAS to one thread before numpy loads (the scripts do), or small eigendecompositions run
~100x slower next to axtb's threads. Freeze a copy of these scripts and of the code under test
for each round: every job imports them when it starts.

- `ts_bench.py OPTIMIZER XYZ OUT.json`: one optimization, counted and checked with a fresh
  analytic Hessian (frequencies, energy, final gradient).
- Another program's gradients: `--program NAME --model JSON --program-keywords JSON --threads N`
  (ts_bench.py and run_set.py) open a session of any qccompute program that offers sessions
  (`qccompute.program.find_program(NAME).open_session(inp)`), for example linus DFT with
  `--program linus --model '{"method": "b3lyp-d3bj", "basis": "def2-svp"}' --threads 8`. The
  default is axtb as before (records unchanged); other programs' records add `program`, `model`,
  `program_keywords`, `threads` and `threads_used` (each result's `execution.threads`).
  `--fmax-ev` sets the common threshold (default 0.001 eV/A).
- `run_set.py OUTDIR --xyz-glob ...`: many, in parallel processes (`--task ts|min|irc`,
  `--extra OPT=JSON`, in the settings names of the qcopt under test,, `--tag OPT=NAME`, `--pairs` for IRC connectivity checks). A run that
  reaches `--timeout` stops inside its own process and is recorded as failed with the gradients
  and Hessians it used. If the final check (a fresh gradient and Hessian at the result) fails,
  the run keeps its counts and records `check_error`.
- `summarize.py RESULTS`: minima and transition states; `irc_summary.py RESULTS`: IRCs, with the
  cost of minimizing their ends.
- OptKing runs through its own driver (`optking.optimize.optimize`) with a computer that calls
  axtb: its step-by-step helper breaks when it rebuilds its coordinates. A request from it for
  an energy alone gets an energy alone, counted as `n_energy`. OptKing 0.5.0 can restart its
  step count indefinitely after failed back-transformations
  ([psi-rking/optking#117](https://github.com/psi-rking/optking/issues/117)), so give it a
  `--timeout`.
- `batch_demo.py OUT.json --data DIR --n 64`: many minimizations with an ML potential, one at
  a time (`qcopt.compute`) and as one list (`qccompute.compute(inputs)`: lockstep, one batch per
  round), with the time spent waiting for gradients (`subprograms_s`) apart from the rest.
- qcopt runs through `qcopt.compute`, with the counted axtb calculator registered as a program
  (`qccompute.program.FunctionProgram`) that runs in the benchmark's process.

Data (Reaction-QM structures, published findings' tables) and results live outside the repo.
- `dft_grid/`: the check behind "The gradient program's integration grid" in
  `docs/choosing-settings.md`. `grid_test.py RECORDS OUT.jsonl` recomputes the gradient on linus's
  grids `linus:3`, `linus:4` and `linus:5` at the structures qcopt converged in the DFT check
  (`RECORDS` holds `dft_ts.jsonl` and `dft_min.jsonl` from the post's supporting pages);
  `restart_test.py RECORDS OUT.jsonl` restarts qcopt from them on `linus:5` (run it next to
  `grid_test.jsonl`). The two `.jsonl` files are the results with qcopt 0.3.0 and afh-linus 0.1.7.

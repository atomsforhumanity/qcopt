# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [unreleased]

## [0.2.0+irc1] - 2026-12-01

0.2.0 with one fix, for the channels paper's mepd (not released on PyPI; a local version, so it cannot be).

### Fixed

- An IRC whose branch made no descent from the transition state ("no descent from the
  transition state", or "did not go downhill from the transition state") fails no more when
  the transition state's leftover gradient was the cause: the transition state is refined
  (a transition-state search from it, from its own Hessian, to a largest atomic gradient of
  min(gmax, 1e-6) Hartree/bohr) and the IRC runs once more from there (`ts_polish` in the
  result's extras). Along a soft transition mode (20-67 cm^-1 in the cases seen) the leftover
  gradient of a structure converged to 1e-3 eV/Angstrom puts the saddle's top beside it, and
  on the uphill side every first step along the mode rose. An IRC that does not fail that way
  runs as in 0.2.0, bit for bit.

## [0.2.0] - 2026-11-07

### Fixed

- A transition-state search that ends where the Hessian has no negative curvature
  (one started at a minimum, for example), or several in an exact Hessian or in the
  frequencies, fails instead of reporting success; an updated Hessian with a strong
  second negative direction is checked with the exact one. So does a minimization whose
  frequencies (or the exact Hessian it ends with) show a saddle point, or that ends
  higher than it started (a program that changed SCF state, for example).
- An IRC whose branch runs out of steps (`max_steps`), does not go downhill from the
  transition state, or stops with its gradient far above `gmax`, or whose end
  minimizations do not converge, fails (`success=False`, frames kept) instead of
  reporting success.
- IRCs: re-evaluating a point for its exact Hessian no longer takes SCF noise for an
  overshoot and overwrites the previous frame, and its result no longer ends the branch
  as flat regardless of the curvature; a failed optional Hessian (end check,
  `hessian_every`) no longer ends the branch; a point already below `gmax` is no longer
  rejected because its gradient points along the step; a first step that crosses a
  valley is shortened too; Gonzalez-Schlegel steps no longer move sideways along a mode that
  carries no gradient; `minimize_ends` no longer repeats an end frame; a branch whose
  steps shrink to nothing ends ("stalled") instead of crawling to `max_steps`.
- An exception inside an optimization or IRC, a crashing evaluator, and missing, NaN or
  infinite energies, gradients or Hessians fail the calculation and keep its frames,
  instead of losing every frame or (for NaN) converging.
- A reused `AxtbEvaluator` computed a later run with an earlier run's calculator (its
  method, charge and molecule). It now also rejects non-axtb specs and specs without a
  method (it used GFN2).
- A Hessian subprogram with the gradient one's program and method but other keywords that
  define the surface (a solvent, an SCF accuracy; not threads or how the Hessian is
  computed) is a separate calculation: its energies and gradients no longer reach the
  frames. Frequencies from a separate Hessian calculation are reported in
  `extras["frequencies"]`, labelled with it, not on the target method's frame; those of
  a cheaper method (another program or method) no longer decide whether a search
  succeeded.
- `ComputeEvaluator`: one unreadable output no longer crashes the batch, and Hessian
  outputs without a gradient (xtb's codec) are paired with the gradient program's, also
  through `RoutingEvaluator`.
- `frequencies=True` with a failed Hessian, and `escape_saddles` that run out at a
  saddle point, fail instead of reporting success.
- Molecules within about 0.2 degrees of linear count as linear (smallest principal
  moment below 1e-6 of the largest): the frequency check took one of their bends for a
  rotation and could pass a linear second-order saddle as a transition state.
- Delocalized internals (`dlc`) no longer crash when a linear molecule bends; internal
  coordinates are rebuilt before a torsion crosses 180 degrees; coordinates that cannot
  be built (coincident atoms) fall back to Cartesians.
- `hessian_every` recomputes exact Hessians (the subprogram's, else finite differences)
  whatever the starting Hessian.
- The Cartesian fallback after repeated back-transformation failures keeps the Hessian
  instead of restarting from the model one.
- Gradient and Hessian counts are the calculations the evaluator ran, failed ones included
  and none when the evaluator itself failed, on every exit; IRC counts include the end
  minimizations.
- The starting trust radius, also after a saddle escape, is kept between `trust_min`
  and `trust_max`.
- Internal coordinates leave out bends and torsions that are singular when built (an
  angle within 5 degrees of 0 or 180), are rebuilt when a bend or a torsion's angle
  collapses toward 0, and a back-transformation that converges to the wrong point (a
  rotation coordinate flipped by pi on a bent, nearly linear fragment) counts as failed.
- RS-P-RFO keeps its step along the climbed mode when the gradient there is tiny (a
  cancellation in the shift); RS-RFO's shift goes down to 1e-100.
- The SR1 part of Bofill's update and TS-BFGS use scale-free skip tests, so steps down to
  about 1e-7 bohr still meet the secant condition.
- IRC steps by the local quadratic approximation (`method="lqa"`) have the requested arc
  length when curvatures differ widely, and stop at the end of the path without
  searching further.

### Changed

- Keyword combinations that did nothing are errors: a guide `mode` needs
  `coordinates="cartesian"`; an IRC's `initial_hessian` cannot be `model` or `identity`;
  `initial_hessian="finite_difference"` cannot be combined with a Hessian subprogram;
  `trust_min` above `trust_max`. Constraints that name a missing atom, are given twice,
  involve only frozen atoms, or hold an angle above 175 degrees raise `ValueError` before
  anything is computed.
- `escape_saddles` is skipped in constrained optimizations.
- Documentation: in internal coordinates `trust` bounds the norm of the internal step;
  benchmark numbers in the keyword docs updated.
- The release workflow runs the tests before publishing; CI also tests Python 3.14.

## [0.1.0] - 2026-11-06

### Added

- First version: minimizations (RS-RFO), transition-state searches (RS-P-RFO with
  TS-BFGS updates) and IRCs (both branches together), as
  `ProgramInput(program="qcopt")` -> `ProgramOutput` with `OptimizationData` or
  `PathData`.
- Lockstep runs of many calculations with one evaluator call per round (`qcopt.run(list)`).
- Evaluators: axtb in-process, qccompute (any program with a codec), Python functions;
  finite-difference Hessians from gradients computed together.
- Lindh model Hessian; BFGS, SR1, PSB, Bofill and TS-BFGS updates; harmonic frequency
  check of the final structure.
- Internal coordinates, the default: TRIC (per-fragment translation and rotation, with
  analytic rotation derivatives) and delocalized internals; rebuilt when they degrade,
  Cartesians when they cannot describe the structure.
- Constraints on distances, angles and dihedrals; saddle escape for minimizations
  (`escape_saddles`).
- A qccodec codec, so `qccompute.compute(ProgramInput(program="qcopt", ...))` works.
- IRCs by Gonzalez-Schlegel steps on the quadratic model (default, step 0.3) or the
  local quadratic approximation; overshoots retried at half the step; an exact Hessian
  decides when a small-gradient branch shows negative curvature; `minimize_ends`.
- Internal-coordinate values and B matrices are cached per geometry, so a TRIC step
  computes each once (8.0 -> 4.6 ms per step on a 16-atom minimization).
- Hessians from another method than the gradients (`hessian=` a different program or
  model, such as GFN2-xTB Hessians for g-xTB): every Hessian request also gets the
  gradient program's energy and gradient (reused when just computed), and frames keep
  only the gradient program's results. On 100 Reaction-QM transition states at g-xTB,
  GFN2 starting Hessians halved the total time.
- The starting-Hessian keyword is `initial_hessian`; `hessian=` in `minimize`,
  `find_ts` and `irc` names the Hessian program only, and other values are errors
  (a string was ignored).

[unreleased]: https://github.com/atomsforhumanity/qcopt/compare/0.1.0...HEAD
[0.1.0]: https://github.com/atomsforhumanity/qcopt/releases/tag/0.1.0

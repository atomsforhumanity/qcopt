# Choosing settings: the evidence behind the defaults

The defaults come from benchmarks on 100 reactions of the Reaction-QM set (Lee et al.,
*Sci. Data* 13, 983 (2026)) with g-xTB 2.0.1 gradients from axtb, against Sella,
geomeTRIC and OptKing on the same gradients (`benchmarks/`). This page says what each
choice was measured against, so you can tell when your system is different.

Unless a line says otherwise, the numbers are those of qcopt 0.3.0 with axtb 0.2.0, as
published in
[qcopt: an open-source optimizer for minima, transition states and reaction paths](https://thestacks.org/publications/qcopt-geometry-optimizer)
(doi:[10.82153/h7r4-k741](https://doi.org/10.82153/h7r4-k741)); its
[supporting pages](https://publications.afh.org/qcopt-geometry-optimizer/si/v1/) hold one
record per run. Numbers marked "earlier round" were measured with qcopt 0.2.0 and axtb
0.1.0 and have not been repeated since.

## The gradient program's SCF accuracy

At axtb's default SCF accuracy (1.0), g-xTB gradients carry noise of the size of qcopt's
convergence threshold. At 100 transition states converged with `accuracy_scale: 0.01`
(largest atomic gradient at most 3.3e-6 Eh/bohr), the gradient recomputed at the default
accuracy had a largest atomic component of 2.4e-5 Eh/bohr in the median and 4.0e-4 at
most; it was above qcopt's threshold in 57 of the 100. With `accuracy_scale: 0.01` in
the gradient program's keywords the noise is gone, for about 12% more time per gradient
(earlier round). axtb also takes the shared targets, such as
`accuracy: {"gradient": 2e-6}`, about a tenth of `convergence.g_tol`. Set one explicitly:
optimizers stall or fail their final checks on noisy gradients. Other programs have the
same issue with their own SCF thresholds.

## The gradient program's integration grid (DFT)

A DFT gradient also carries the error of its integration grid. Unlike SCF noise, that
error is the same at every step, so the optimizer converges without trouble, but to the
stationary point of the surface the grid defines. With linus's default grid (`linus:3`)
the error is about 1e-4 Eh/bohr
([linus's grid page](https://linus.docs.afh.org/0.1/grids/)), five times qcopt's
threshold; on `linus:5` it is below 5e-6 for B3LYP.

We took the 30 structures that qcopt converged on the default grid in the published DFT
check (10 transition states and 20 minima, B3LYP-D3(BJ)/def2-SVP) and recomputed their
gradients on `linus:5` (afh-linus 0.1.7; `benchmarks/dft_grid/`). The largest atomic
gradient was 4.5e-5 Eh/bohr in the median and 1.1e-4 at most: above the threshold at all
30. Restarted on `linus:5`, every calculation converged again. A minimization took 2 to
10 more gradients (median 5) and a transition-state search 2. The energy fell by at most
0.0005 kcal/mol, and no atom moved more than 0.06 bohr.

The default grid is therefore enough for energies and barriers. Where the structure
itself has to be converged to the threshold, for example to compare it with another
program's, give the gradient program the finer grid:

```python
{
    "program": "linus",
    "calctype": "gradient",
    "model": {"method": "b3lyp-d3bj", "basis": "def2-svp"},
    "keywords": {"grid": "linus:5"},
}
```

A gradient on `linus:5` takes about 2.8 times as long as on `linus:3` (linus's
measurement), so converging on the default grid and restarting from the result on
`linus:5` should cost less than a whole run on `linus:5`; we did not time the latter.
The restarted transition-state searches kept their Hessian on the default grid. qcopt
does not set the grid for you, and other DFT programs have the same trade-off with
their own grids.

## `convergence.g_tol`

The largest atomic gradient below 0.001 eV/angstrom (1.94e-5 Eh/bohr). It is the
threshold at which AFH's g-xTB transition states stopped carrying spurious imaginary
modes (mepd's KAIST benchmark, 2026-10-19). Looser thresholds converge in fewer steps but
stop short of the stationary point. At 4.5e-4 Eh/bohr, the force criterion among
geomeTRIC's defaults, the 200 minimizations took a median of 13 gradients instead of 34,
and 56 of them stopped at a structure that still has an imaginary mode, against 3 at the
default. The 100 transition-state searches took a median of 8 gradients instead of 12 and
found 99 transition states instead of 100.

## `coordinate_system`

`auto` is translation-rotation internal coordinates (`tric`). On the 200 minimizations the
median was 34 gradients, against 97.5 in Cartesian coordinates; 197 minima were found
either way. On the 100 transition-state searches it was 12 gradients against 16, and all
100 were found either way. `auto` falls back to Cartesian coordinates when atoms are
frozen or there are fewer than three.

## `hessian.initial` and the Hessian program

- **Minima** start from Lindh's model Hessian (`auto` without a Hessian program). An
  exact starting Hessian lowered the median from 34 to 24 gradients and found all 200
  minima instead of 197, but one g-xTB Hessian takes as long as about 30 gradients in
  axtb, so it does not pay in time. It can where Hessians are cheap, or where a
  minimization must not stop on a saddle point (see `escape.attempts` below).
- **Transition states** need curvature along the reaction mode: `auto` uses the Hessian
  program's, else finite differences of gradients (6N gradients).
- **A cheaper Hessian program** is usually the best trade. On the 100 transition states
  at g-xTB, GFN2-xTB starting Hessians (`hessian_program=gfn2`) halved the total time and
  found a first-order saddle in all 100 (98 the same as from the exact start); a GFN2-xTB
  Hessian took as long as about 8 gradients (earlier round).
- Frames always hold the gradient program's energies and gradients. A cheaper method's
  frequencies are reported but decide nothing; with the method's own Hessians,
  `freq.check` makes them decide.

## `hessian.recompute_every`

Recomputing the exact Hessian every few steps did not pay at g-xTB: on the same
benchmark, where a Hessian cost about 28 gradients, every schedule tried (1, 3, 5) cost
more than the default (`0`: start, then quasi-Newton updates). With a lower-level Hessian
program it also replaces the updated Hessian, which loses the target method's curvature
(GFN2 Hessians every step: 67 of 100 g-xTB saddles). At GFN2-xTB itself, where a Hessian
is cheap, schedules roughly break even. (All of this paragraph: earlier round.)

## `irc.step` and `irc.method`

The default is Gonzalez-Schlegel's constrained step (`gs2`) of 0.3 bohr amu^1/2, solved on
the quadratic model with one gradient per step. On the 100 IRCs, 68 connect the
reaction's reactant and product, as many as Sella's, with a median of 352 gradients
including the minimization of both ends (Sella 404.5, geomeTRIC 368). The two minimized
ends are those of Sella's IRC in 90 of 99. In 15 IRCs a branch reached
`convergence.max_iter` (300 steps) and in 1 it stopped because the energy rose;
`ends.minimize` completes those.

The step and the method were chosen in an earlier round at the default SCF accuracy:
Gonzalez-Schlegel steps at 0.3 reached the same minima as Sella in all 100 IRCs with a
median of 375 gradients (ends included), against 528 for the local quadratic
approximation at 0.1; LQA at 0.3 and GS2 at 0.5 each ended one IRC in another minimum.

## The IRC's end test (`convergence.g_tol`, `ends.minimize`)

An IRC branch ends once its largest atomic gradient is below 5e-4 Eh/bohr with positive
curvature: an IRC stops short of the minimum by design, and minimizing the ends
(`ends.minimize`, or separately) finishes the descent. In 23 of the 84 IRCs that finished,
a minimized end dropped by more than 1 kcal/mol. Other programs' IRCs stop short as well:
it was 65 of 99 for Sella's (run to a largest force of 0.1 eV/angstrom) and 30 of 94 for
geomeTRIC's.

From a very soft transition state the first step can already meet the test: from a
g-xTB saddle with a 27.5i cm^-1 mode (Reaction-QM rxn_043), both branches ended after one
step, about 20 kcal/mol above the minima their minimizations reached. Use
`ends.minimize` for such systems.

## `escape.attempts`

Off by default (`0`), because the check costs a Hessian. A minimization can converge on a
saddle point: 3 of the 200 did. With `escape.attempts: 1`, qcopt checks the frequencies of
the converged structure and, at a saddle point, displaces it both ways along the
imaginary mode, minimizes the two sides together and keeps the lower. Stepping one way
is a coin toss, because the gradient left at a converged saddle point is noise: on 98
g-xTB transition states that join two distinct minima, a one-way step along the leftover
gradient reached the lower minimum in 54. The escape reached it in 88, and in the other
10 a third minimum nearby (5 lower, 5 higher), never the higher of the two.

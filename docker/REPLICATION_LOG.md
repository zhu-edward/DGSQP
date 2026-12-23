---
venue: ICRA
year: 2023
repo: zhu-edward__DGSQP
url: https://github.com/zhu-edward/DGSQP
commit: 46f8f7f
paper: A Sequential Quadratic Programming Approach to the Solution of Open-Loop Generalized Nash Equilibria
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/run_paper.sh, docker/run_script.py, docker/evaluate.py, docker/check_solutions.py
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: none (the paper's experiments use random initial states; seeds are in the scripts)
demo: "First 60 samples of the authors' ramp merge and racetrack experiments (DG-SQP, ALGAMES on 12), compared with the paper, plus an independent KKT and best-response check; run_paper.sh runs all experiments in full"
run_command: docker build -t osrr/zhu-edward__dgsqp:demo . && docker run --rm osrr/zhu-edward__dgsqp:demo
result: partial
result_detail: "All paper numbers reproduced at ICRA commit 128ae50 with full samples: racetrack DG-SQP 814/1000 (paper 814), ALGAMES 628 (618); Table I all 24 counts within 3 of 200; merge 99.4 % in 12.1 iterations (99.3 %, 12); ablation median stationarity 8.9e-4 vs 19.76 (9.4e-4 vs 19.76). Own check of 60 converged solutions FAILS the preset limit: KKT 53/60 (57 needed), best response 57/60 (54 needed), because the code also counts relative-tolerance stops as converged; with the KKT tests at 1e-3 only, for both solvers, the racetrack is 678 vs 586"
fixes: "ICRA commit 128ae50 fetched instead of main (later paper); Python 3.8, casadi 3.5.5, numpy 1.23.3, scipy 1.9.1; Debian bookworm base (bullseye security packages gone, 404); wrapper records solves because the scripts have save_data = False; Matplotlib kept on Agg; pdb.set_trace() in IBR.py made a no-op"
image_size: 634 MB
build_minutes: 1
work_minutes: 80
date: "2026-12-23"
---

## Summary

DG-SQP finds open-loop generalized Nash equilibria (GNE) of dynamic games with one QP per iteration. All four simulation experiments of the ICRA paper were run with the authors' unchanged scripts, settings, seeds and sample numbers, and every success count, iteration count and ablation median agrees closely with the paper (criteria C1 to C4 pass).

The fifth criterion, an independent check of 60 "converged" solutions, fails: 53 meet the KKT conditions to 2e-3, 57 were required. The solver also reports success when its steps become small ("relative tolerance"), and such points often do not satisfy the KKT conditions. The overall criterion is therefore **FAIL** and the result **partial**, although the numbers of the paper are reproduced.

## Repository

- `main` (46f8f7f, May 2024) belongs to the later racing paper (arXiv 2404.00186). There are no tags or other branches. The ICRA code is commit 7104530 (27 September 2022, "Update to repository for ICRA submission"); **128ae50** (21 April 2023) only repairs an import in `process_data_comp.py` and is the last commit before the T-RO update, so it was used.
- At that commit the QP solver is OSQP through CasADi, the comparison solver is the authors' Python version of ALGAMES. CPLEX, PATH and HSL are not used by the ICRA paper or by this commit, so no licensed solver had to be replaced. IPOPT (warm starts, our check) uses MUMPS.

## Steps

1. Read the paper (arXiv v2) and the history, chose the commit, and wrote the criterion:

   Pass criterion, written 2026-12-23 before the first run (all runs with the authors' scripts, settings and seeds at commit 128ae50; full sample numbers unless the timing batch shows that they do not fit):

   - **C1, racetrack (Sec. VI.B.1, Fig. 5; seed 0, 1000 samples).** DG-SQP success rate within 5 points of 81.4 %, ALGAMES within 5 points of 61.8 %, and DG-SQP / ALGAMES >= 1.2 (paper 1.317).
   - **C2, Table I (seed 1, 12 cells x 200 trials).** For each solver, "# Conv" within 15 of the paper in at least 11 of the 12 cells; DG-SQP above ALGAMES in the six cells where the paper's gap is 10 or more.
   - **C3, ramp merge (Sec. VI.A; seed 1, 1000 samples).** Success rate >= 98 % (paper 99.3 %), mean iterations of the converged trials within 3 of 12.
   - **C4, ablation (Sec. VI.B.2, Fig. 6; seed 1, theta = 90, N = 25, 200 trials).** Median final stationarity <= 1e-3 with the proposed merit function and line search (paper 9.369e-4) and >= 1 without them (paper 19.76).
   - **C5, independent check of 60 converged DG-SQP solutions.** Own dynamics, constraints and derivatives: KKT residuals and constraint violation below 2e-3 in at least 95 %; and in at least 90 % no player can lower its own cost by more than 1e-2 * max(1, |J|) when IPOPT solves its best response from the given solution.
   - PASS = C1 to C5 all hold. Solve times are reported, not judged (shared host).

   (The tolerances are about two standard deviations of the difference of two independent binomial samples: 200 trials at 85 % give +-14, 1000 trials at 62 % give +-4.3 points.)

   Sample numbers, decided after the timing batches and before the first counted run: DG-SQP takes 0.02 to 1 s per solve, ALGAMES 0.1 to 60 s; the full numbers of the paper need about 7 CPU hours, i.e. 3.5 h on 2 CPUs, so everything runs with the authors' full numbers (racetrack 1000 x 2 solvers, Table I 2400 x 2 solvers, merge 1000, ablation 600 x 2 variants).

2. Image: the first build on `python:3.8-slim-bullseye` failed (`404 Not Found` for `perl-base` in `bullseye-security`); the bookworm base works.
3. The scripts have `save_data = False` and hard-coded sample numbers. `docker/run_script.py` runs them unchanged with `runpy` and records each `solve()`. The random samples do not depend on the solvers, so the ALGAMES solves were spread over processes; the initial states of both solvers were checked to be identical.
4. The racetrack job stopped at its 15th sample: `IBR.py:256` calls `pdb.set_trace()` when IPOPT finds no best response (`bdb.BdbQuit` without a terminal). The script itself handles this case (it keeps the PID warm start), so the breakpoint was made a no-op and the job restarted from the beginning.
5. While testing the checker on ten merge solutions, before the counted check, the best-response limits were changed from 0 to the violation that the given solution already has. Otherwise IPOPT may have no feasible point.
6. Full run: 13:22 to 21:27, two CPUs, one container, exit code 0; about 16 CPU hours instead of the estimated 7, because diverging ALGAMES solves are slow. Then the image was rebuilt with the final files and the short demo was run.

## Result

CPU: Core i7-11700KF, 2 CPUs; host load 13.5 at the start, 6.4 at the end. The paper used a 2.5 GHz 11th-generation Core i7. Times are indicative.

| Experiment | Paper | Here |
| --- | --- | --- |
| Racetrack, DG-SQP converged / failed / max. iterations | 814 / 13 / 185 (sum 1012) | 814 / 20 / 166 |
| Racetrack, ALGAMES | 618 / 203 / 179 | 628 / 195 / 177 |
| Racetrack, ratio | 1.317 | 1.296 |
| Merge, success | 99.3 % | 99.4 % (994/1000) |
| Merge, mean iterations | 12 | 12.1 |
| Merge, mean time; share within 0.8 s | 0.46 s; 96 % | 0.50 s; 91 % |
| Ablation N = 25, median stationarity, proposed / plain | 9.369e-4 / 19.76 | 8.862e-4 / 19.76 |
| Table I, ALGAMES failures by divergence | 68.1 % | 68.0 % (153/225) |

Table I, paper / here (200 trials each; solves = mean number of QPs or linear systems; time for DG-SQP):

| theta, N | DG-SQP conv. | ALGAMES conv. | DG-SQP solves | ALGAMES solves | DG-SQP time [s] |
| --- | --- | --- | --- | --- | --- |
| 45, 10 | 200 / 200 | 200 / 200 | 3 / 3.2 | 9 / 8.9 | 0.02 / 0.02 |
| 45, 15 | 199 / 199 | 199 / 199 | 6 / 6.4 | 16 / 16.1 | 0.06 / 0.07 |
| 45, 20 | 199 / 199 | 189 / 187 | 14 / 13.8 | 28 / 26.8 | 0.24 / 0.28 |
| 45, 25 | 185 / 187 | 172 / 173 | 17 / 17.6 | 36 / 36.5 | 0.49 / 0.78 |
| 75, 10 | 200 / 200 | 200 / 200 | 3 / 3.5 | 12 / 11.6 | 0.03 / 0.05 |
| 75, 15 | 199 / 199 | 192 / 192 | 9 / 8.6 | 23 / 23.4 | 0.09 / 0.14 |
| 75, 20 | 195 / 193 | 180 / 181 | 21 / 20.8 | 39 / 39.8 | 0.44 / 0.52 |
| 75, 25 | 169 / 168 | 136 / 137 | 25 / 25.3 | 64 / 64.6 | 0.89 / 0.95 |
| 90, 10 | 200 / 200 | 198 / 199 | 4 / 3.8 | 12 / 13.0 | 0.03 / 0.04 |
| 90, 15 | 197 / 197 | 193 / 193 | 9 / 9.2 | 28 / 27.5 | 0.10 / 0.15 |
| 90, 20 | 193 / 194 | 167 / 170 | 25 / 24.4 | 57 / 58.4 | 0.41 / 0.55 |
| 90, 25 | 172 / 173 | 142 / 144 | 17 / 16.7 | 77 / 79.2 | 0.47 / 0.60 |

Of the failed Table I trials, 64 of 91 for DG-SQP and 0 of 225 for ALGAMES end feasible to 1e-3, as the paper says.

Verdicts: C1 PASS, C2 PASS (12/12 and 12/12 cells, 6/6 gaps), C3 PASS, C4 PASS, **C5 FAIL**:

```
[evaluate] PASS
[check] 60 solutions: KKT within 0.002: 53; no player improves by more than 0.01: 57
```

### What the independent check shows

- `DGSQP.solve` returns `status = True` for `conv_abs_tol` (KKT residuals below 1e-3) and for `conv_rel_tol` (five iterations in a row with small steps, feasible to 1e-3). The paper mentions this stop in Section V and says the point "may not be a local GNE", but defines a successful trial as one that meets the KKT conditions to 1e-3. `process_data_*.py` counts both.
- All 7 solutions that miss the KKT limit are `conv_rel_tol`: 4 racetrack, 3 merge. The merge ones miss it narrowly (complementarity 2.0e-3 to 2.5e-3) and no player gains there. Of the racetrack ones, 3 have no confirmed best response (IPOPT did not finish; they count as not passed) and stationarity up to 1.2. Every `conv_abs_tol` solution in the sample passes both tests.
- Counts by type of stop, not part of the criterion. **They do not compare the two solvers fairly**, see the next section:

| | DG-SQP all / `conv_abs_tol` | ALGAMES all / `conv_abs_tol` |
| --- | --- | --- |
| Racetrack | 814 / 650 | 628 / 607 |
| Table I, 90, 25 | 173 / 150 | 144 / 144 |
| Table I, 75, 25 | 168 / 139 | 137 / 137 |
| Table I, 45, 25 | 187 / 142 | 173 / 172 |
| Merge | 994 / 527 | not run in the paper's script |

- In 65 of the 164 relative-tolerance stops on the racetrack, a predicted position lies within 1e-5 m of a jump in track curvature (0 of the 650 absolute ones). The track has piecewise constant curvature, so the dynamics are not twice differentiable there, as Assumption 1 of the paper requires. Do the solver's steps stall at these jumps? Likely, not proved.

### The same convergence test for both solvers (added for the pull request)

The two solvers do not test the same thing. `DGSQP.py` tests the largest product `|lambda_j C_j|`; `ALGAMES.py:330` tests `comp < opt_tol`, where `comp` is the signed sum `lambda^T C`, without an absolute value. The multipliers are never negative there, so `comp` is negative for a point inside the constraints and the test passes at any size. The original ALGAMES (Julia, `solver_methods.jl`) has no complementarity test. The paper asks for `|lambda^T C| <= eps3`.

1. *Repeated solves.* Every racetrack solve that ended with `conv_rel_tol` (164 DG-SQP, 21 ALGAMES) or with `|comp|` >= 1e-3 (182 ALGAMES) was run again with the relative stop off and `abs(comp)`, same start and same limit of 50 iterations. Most of the ALGAMES solves only stopped too early: 161 of the 182 converge if they continue. The same was done for the cell theta = 90, N = 25 of Table I.

| | As released, DG-SQP / ALGAMES | Ratio | KKT tests at 1e-3 only | Ratio |
| --- | --- | --- | --- | --- |
| Racetrack (1000) | 814 / 628 | 1.30 | **678 / 586** | **1.16** |
| Table I, 90, 25 (200) | 173 / 144 | 1.20 | **156 / 137** | **1.14** |

2. *One measure for the points as released.* For each saved solution a linear program looks for the smallest tolerance at which any multipliers >= 0 satisfy stationarity and complementarity (the same function for both solvers, dynamics as equality constraints). Racetrack, DG-SQP / ALGAMES: 730 / 420 at 1e-3, 748 / 468 at 2e-3, 791 / 581 at 1e-2 (largest product); 691 / 287 at 1e-3 with the sum of the products. So 80 of the 164 relative stops of DG-SQP are KKT points to 1e-3 with better multipliers than those of the solver.

DG-SQP is ahead in every count, but the size of the lead depends on the test. The first table is the fair one for the solvers; the second describes the points that the released code returns.

A related detail: at a `conv_rel_tol` stop `ALGAMES.py` does not store `q_pred` and `u_pred`, so they still hold an earlier solve (21 racetrack trials). The counts are not affected.

3. *The points after the repetition, with the linear program of item 2.* At 1e-3 (largest product) 678 of the 678 DG-SQP points and 513 of the 586 ALGAMES points pass (530 at 2e-3, 584 at 1e-2). ALGAMES measures stationarity with its penalty term included, which can hide a slightly negative multiplier.

### Ramp merge with the initial guess of car 3 (added for the pull request)

`DGSQP_merge_monte_carlo.py` sets `car2_q_ws[0]` twice (lines 487 and 488) and never `car3_q_ws[0]`, so the collision filter sees car 3 standing at the origin, where car 1 starts. With line 488 corrected, all 1000 samples were run again: **997 converge (99.7 %) in 10.9 iterations**, against 994 in 12.1 as released. The filter as released rejects most samples in which car 1 starts near or behind the origin (792 of the 1000 samples of the corrected run would be rejected), so the median start of car 1 is 0.18 m instead of -0.02 m. None of the 1000 released samples has a real collision with car 3 in its guess. So the slip does not improve the published result.

### Versions and the present main (added for the pull request)

- At the ICRA commit the racetrack and curve scripts fail with CasADi 3.6 or newer (`ca.mod` was removed; `ca.fmod` remains). Tested: 3.5.5 has it; 3.6.0, 3.6.4, 3.6.7, 3.7.0 and 3.7.2 do not. The merge script runs with the newest versions (Python 3.12, CasADi 3.8.2, NumPy 2.5.5).
- `main` (46f8f7f) already uses `ca.fmod`. Three samples of the racetrack and curve scripts run there with our fixed versions; with the newest versions the curve script runs, and the racetrack script gave no result in our limit of 250 s.
- On `main` the merge script stops with `AttributeError: 'DynamicsConfig' object has no attribute 'mass'`, with old and new versions. With `UnicycleConfig` instead, the next error is a missing `use_mx` in `CasadiKinematicUnicycle`.
- `ALGAMES.py` and the merge script are the same on `main` as at the ICRA commit; `DGSQP.py` has changed but still has the relative stop.

### Short demo

```
C1 racetrack DG-SQP : converged 47/60 (78.3 %) ...
C1 on the same 12 samples: DG-SQP 9, ALGAMES 7
C3 ramp merge: converged 60/60 (100.0 %, paper 99.3 %), iterations 11.7 (12)
[evaluate] PASS
[check] 15 solutions: KKT within 0.002: 13; no player improves by more than 0.01: 14
[demo] RESULT: FAIL
```

The demo applies the same check to 15 solutions, so it ends with FAIL (exit code 1) for the same reason as the full run.

**The demo of the pull request is different.** Its result depends only on the success rates of the first 60 samples (the short forms of C1 and C3), and the check of 15 solutions is printed for information. It ends with PASS. It was chosen after the results were known and does not replace the criterion: the full criterion failed in one of its five parts (C5).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/zhu-edward__DGSQP.git
cd zhu-edward__DGSQP
docker build -t osrr/zhu-edward__dgsqp:demo .
docker run --rm osrr/zhu-edward__dgsqp:demo          # about 5 minutes
mkdir -m 777 results                                           # everything, about 8 hours on 2 CPUs
docker run --rm -v "$PWD/results:/out" -e OUT=/out osrr/zhu-edward__dgsqp:demo bash /opt/demo/run_paper.sh
```

## Limitations / notes

- Deviations: library versions chosen by date (the authors give none); breakpoint disabled; two processes at a time on a shared host. The racetrack DG-SQP job ran beside two others, so its time (0.32 s) is too high; the short demo gave 0.17 s for the first 60 samples.
- The full run used the scripts mounted into an image built from the same Dockerfile. `run_script.py` was edited during it (breakpoint; warm starts of unused samples skipped). The racetrack DG-SQP job was then run separately in the same container. `run_paper.sh` with the final files was not repeated from start to end.
- The paper's racetrack counts for DG-SQP add up to 1012, not 1000. The success count, 814, is the same here.
- Differences between scripts and text, all kept as released: the racetrack script starts both solvers from one round of best responses (the paper mentions only the PID guess, for the curved track) and has no progress term (c_p = 0); in the ablation the blocking car is "car 2" and also has a proximity cost that the paper does not list. The terminal cost is atan(s_other - s_own), which rewards being ahead as the text says; the sign printed in Eq. (20b) is the opposite.
- `DGSQP_merge_monte_carlo.py` sets `car2_q_ws[0]` twice and never `car3_q_ws[0]`, so the collision filter for initial guesses sees car 3 at the origin. This changes which samples are accepted; the effect is measured above.
- Not run: `DGSQP_ALGAMES_monte_carlo_chicane.py` and `DGSQP_monte_carlo_agents.py` (no numbers in the paper), the `race` scripts, the code on `main`, and ALGAMES on the merge (commented out by the authors; the paper quotes 99.5 % from another paper). Figures 3 to 6 were compared by their numbers, not redrawn.
- The best-response test is local: IPOPT starts at the given solution.

## Reviewer note (2026-12-23)

- **Counts recomputed from the raw result files:** racetrack DG-SQP 814 and ALGAMES 628 of 1000 (paper 814 and 618); all Table I counts agree with the table above.
- **The strict count of the log needs a correction.** The paper calls a trial successful if the KKT conditions (6) hold with tolerance 1e-3, including |lambda^T C| <= eps3. Neither count applies this:
  - DG-SQP also counts stops with small steps (`conv_rel_tol`, 164 of the 814 on the racetrack). The paper itself says that such a point may not be a local GNE. Their median stationarity is 4.4e-2.
  - ALGAMES tests `comp < self.opt_tol` without an absolute value (`ALGAMES.py:330`). `comp` is lambda^T C, which is negative for a feasible point, so this test nearly always passes. 182 of its 607 `conv_abs_tol` stops have |comp| above 1e-3 (up to 4.3).
  - With all conditions at 1e-3 for both, the recorded values give 650 (DG-SQP) against 425 (ALGAMES). **Corrected on 2026-12-23: this is not a fair count either**, because most of the ALGAMES solves only stopped too early and converge if they continue. With the affected solves repeated under the same tests, the racetrack gives **678 against 586, a ratio of 1.16** (1.30 as released). DG-SQP stays ahead, but its lead becomes smaller, not larger. See "The same convergence test for both solvers".
- **Why partial:** the paper's numbers are reproduced with full sample numbers, better than in most of our replications, but one part of the criterion written before the first run (C5, our own check of the solutions) failed, and a failed criterion is not turned into a success afterwards.

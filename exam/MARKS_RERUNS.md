# Marks for "places": who may choose the tasks for a rerun?
Written December 22, 2026, 16:46, before the first look at any result of the four exam lists. (Counts of systems, tasks and runs were seen, results not.)

Programs, frozen (SHA-256): `exam.py` `be1f988571c13bd0248ee729eb17cb945e0ae9bb8ab157df4f1caacc334b47fe`, `fetch.py` `a1200eb45fe64bc4fcd2eeb2a80e401c3fe02798018a81811e8cc4430182761b`, `twins.py` `947e5fcfa65c9f5909bbe4f89803b9008381b94751f349356c749c207faa9c76`.
Tables: `swe_py.npz` `e79e346e…`, `swe_ml.npz` `647598b3…`, `tb20.npz` `4b745d7b…`, `arx0226.npz` `7de816f2…`, `arx0326.npz` `96fdca04…`.

**Seen before:** the theorems with exact proofs by program (`theory_check.py`). 60 made-up boards with known truth: corrected slope 1.000 (± 0.001), plain average 0.74 (two runs) and 0.65 (three runs), others choose 1.001, luck left 0.55 and 0.40. One practice list (MathArena, ArXivMath of December 2025 and January 2026, 20 systems, 40 questions, 4 runs): corrected 1.005, plain average 0.81, new runs only 0.62, others choose 1.001, luck left 0.62 and 0.46, luck's share 0.64, second chance +7.1 points, neighbors swap 0.39 (forecast 0.40).

**The four exam lists** (public, open licenses, several runs per task; only systems with full data):
1. SWE-rebench, Python, spring 2026: 28 systems, 110 tasks, 5 runs (CC BY 4.0).
2. SWE-rebench, five languages, July 2026: 16 systems, 111 tasks, 5 runs (CC BY 4.0).
3. Terminal-Bench 2.0: 63 systems, 89 tasks, 5 runs (Apache 2.0, collection by Yoonho Lee).
4. MathArena, ArXivMath of February and March 2026: 14 systems, 62 questions, 4 runs (CC BY-SA 4.0).

"First ten" = the ten best over all runs. Every run gets its turn as the first one. Slope = size of the estimated gaps over the size of the gaps in runs the estimate has not seen (1 = right). Luck left = noise of a score from run luck, as a share of one run's.

- **Mark 1 (main): the right size.** Two rules get slope 1 within 0.06 with two runs in all four lists, and within 0.10 with three runs in lists 1 to 3: (yellow) rerun only where the two differ, all runs of A against all runs of B, draws don't count; (green) each system gets reruns where the *others* are split, plain average.
- **Mark 2: the usual way is wrong.** The plain average on the tasks rerun because the two differed: slope at most 0.85 with two runs in all four lists, at most 0.78 with three runs in lists 1 to 3.
- **Mark 3 (red):** "failed tasks get one more try" adds at least 4 points on average for the first ten in every list, and in at least three lists the luckiest of the ten gains at least 3 points more than the least lucky.
- **Mark 4: one run already holds the run luck.** (a) Luck's share of the paired spread (tasks on which two systems differ) lies between 0.5 and 0.95 for the first ten in every list. (b) Whole runs don't share luck: score moves between runs over independent luck, averaged over all systems of the four lists, within 0.85 to 1.15.
- **Mark 5: the green rule saves money.** For the first ten in every list: +0.5 runs leaves at most 0.66 of the luck (even reruns: 0.75), +1 run at most 0.47 (even: 0.50). The forecast from one run is within 0.06 of the truth each time.
- **Mark 6: places.** First ten, all 45 comparisons at once, new tasks from the same source: at most 2 places after one run in every list (average over the runs). With endless reruns at least one more in at least three lists.
- **Mark 7: does the order survive?** Neighbors among the first ten swap in the next run in 35 to 50% of the cases in every list, and the forecast from one run is within 0.07 of that.

Guess: mark 1 80%, 2 85%, 3 60%, 4a 80%, 4b 60%, 5 50%, 6 70%, 7 70%.

**Checks, no marks:** luck left for the yellow rule against even reruns at the same price (I expect only a small gain). Built-in drift alarm (about 5% with three runs). Lead of the first after one run, corrected, and in unseen runs. Twins (`twins.py`): systems with ten or more runs, first five against the next five.

**What this can't show:** all runs of a list were made by the same people with the same set-up, so a changed server or tool between first run and rerun isn't tested. Five runs is the most we have. Results are grouped; no system or team is named.

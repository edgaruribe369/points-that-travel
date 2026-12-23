# Marks for "Who earned the points?", fixed before the exam

Written: 2026-12-22 16:33:06 PST. Programs at that time (first 16 signs of SHA-256): who.py 7ff7043a63bd965c, exam_fh.py c56772d0b66f35f0, other_boards.py ac8ad117ff15c58c, boards.py a3498c08249edcde.

## What I had already seen (so it doesn't count as a prediction)
- **FrontierHarness v1.1** (the exam: 22 harness setups x 5 models x 62 tasks x 4 attempts): the README's average pass rate of each harness over all models (50.6 to 61.9 percent), its remark that ranks change between models, and two or three raw rows while I looked at the format. I haven't computed anything from its outcomes.
- **Terminal-Bench 2.0** (49 models, 40 harnesses, 133 pairs, mostly 5 attempts): everything. This is my practice board. A harness gain arrived on the next model at 0.21 (weight by squares) to 0.56 (every swap the same weight), error about 0.15 to 0.28. A model gap arrived in the next harness at 0.89 to 0.91.
- **Right fit**: its table of scores. **Harness buy, 45 hard tasks**: its published median flips (rerun 13, harness swap 13, model swap 26 percent). All other boards: only their structure.

## Words
A *swap* exchanges one harness for another with the same model (or one model for another in the same harness). The *arrival* of a gain is the mean of (gain on model A) x (gain on model B) over all swaps and all pairs of different models, divided by the mean squared gain as seen on one model. It is the best multiplier for a forecast "gain on B = multiplier x gain seen on A". Every swap has the same weight.

## The exam on FrontierHarness (program exam_fh.py, one run, no changes afterwards)
| mark | what must happen | my guess |
|---|---|---|
| A1 | Less than half of a harness gain arrives on the next model: arrival between 0.20 and 0.50 | 0.36 |
| A2 | A model gap arrives in the next harness at 0.80 or more | 0.85 |
| A3 | Hidden model, four known models: my forecast (multiplier learned from the four others only) has a smaller squared error, summed over the five hidden models, than "no gain" AND than "the full average gain" | 0.80 and 0.93 of their errors |
| A4 | Hidden model, one known model: my forecast beats "no gain" AND "the full gain"; believing the full gain is worse than believing nothing | 0.90 of the error of "no gain" |
| A5 | Same price, four runs: four models once beat one model four times (summed error smaller, and for at least 4 of 5 hidden models) | error ratio 0.96 |
| A6 | The winner on one model: the share of its lead over the average harness that arrives on the next model is within 0.20 of A1 | 0.36 |
| A7 | Two models agree which of two harnesses is better as often as 1/2 + arcsin(arrival)/pi says, within 0.03 | 0.62 |
| A8 | The four shares (model, harness, pair, luck) from attempts 1-2 and from attempts 3-4 differ by at most 0.06 (task by task) and 0.15 (points) | |
| A9 | Attempts with the same number in different cells don't share luck: at most 0.01 of p(1-p) | 0.000 |
| A10 | 400 random reruns on a one-run board give the luck: at least 90 percent of 200 draws within two standard errors of the value from all attempts | 0.95 |
| A11 | On a one-run board the ceiling for luck (error of a forecast from other people's runs) is above the true value and at most 1.5 times as large | 1.15 |
| A12 | Four published models are worth n of my own tasks: formula and direct count agree within a factor of 2 | 35 tasks |

## The other boards (program other_boards.py)
Rule for the choice, made on structure alone: at least 3 models in the same two harnesses and at least 40 tasks. That gives 14 boards: HarnessTax (3), Right fit, Harness buy (2), Pairing, Harbor index, HAL (6).
| mark | what must happen |
|---|---|
| B1 | A harness gain arrives at less than one half on at least 9 of the 14 boards |
| B2 | A model gap arrives better than a harness gain on at least 11 of the 14 boards |
| B3 | Median over the boards: harness gain between 0.10 and 0.50, model gap at least 0.70 |

## How it counts
Hit or miss as written, no repairs. If A1 and B1 both miss, the main sentence ("less than half arrives") is dead. If A3 or A4 misses, the forecast isn't worth publishing as a tool. On simulated boards (5 x 22 x 62 x 4) where the theory holds, A3 to A11 are hit in about 9 of 10 cases each. A5 (4 of 5 models) and A12 are the shakiest. If the true portability were 0.9 instead of 0.45, A1 would miss in about half of the boards.

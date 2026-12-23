# points-that-travel

**A new harness brings five points more with one model. How many of them will arrive with yours? And if some tasks are run again, which results may count?**

An AI agent is a language model in a *harness*: the program that gives it tools, reads its answers and decides when to stop. Leaderboards list pairs of a model and a harness. This small tool reads two things from such a table that the ranking doesn't show.

1. **How much of a harness gain arrives on the next model.** We call this share beta. It can be computed even if every task was run only once.
2. **What you may report after a rerun.** Repeating only some of the tasks can bend a score. Whether it does depends on who chose the tasks.

The short answer to the first question: on the one complete board with many harnesses and repeated runs, 0.44 of a seen gain arrived (95% range 0.25 to 0.65 for other harnesses), and 0.63 if luck is taken out. On small boards the answer is mostly open.

The short answer to the second: decide about reruns before you look at the totals, and write down who chose the tasks.

## Use it

```
pip install numpy
python points.py board example/one_run_per_task.csv
```

The file has one line per run: `model,harness,task,run,solved`. The example is a public board with 3 models, 6 harnesses and 100 tasks ([source](data/SOURCES.md)). This is what the tool says about it:

```
3 models, 6 harnesses, 100 tasks, 1.0 runs per task

HOW MUCH OF A HARNESS GAIN ARRIVES (15 swaps of two harnesses)
  Swapping the harness typically moves the score of one model by 22.2 points.
  beta = 0.43: the share that arrives on the next model (standard error 0.08 for the choice of models, 0.24 for the choice of harnesses)
  For a model that was not tested ('no gain' has the error 1):
    average gain of 1 model : believe 0.43 of it (error 0.81); the full gain has error 1.14, worse than ignoring it
    average gain of 2 models: believe 0.60 of it (error 0.74); the full gain has error 0.85, better than ignoring it
    average gain of 4 models: believe 0.75 of it (error 0.68); the full gain has error 0.71, better than ignoring it
    average gain of 8 models: believe 0.86 of it (error 0.63); the full gain has error 0.64, better than ignoring it
  The other way round: a gap between two models is typically 17.3 points, and 0.06 of it arrives in the next harness.

LUCK OR A SPECIAL FIT?
  Too few runs were repeated, so nobody can tell the two apart here.
  Luck is at most 0.05 of a seen squared gain. Without luck, between 0.43 and 0.46 of a gain is shared by the models.
  400 repeats of random runs would show this share to within 0.01 on this board: python points.py repeat example/one_run_per_task.csv
```

## Which reruns may count?

| who chose the tasks that were run again | what to report for them |
|---|---|
| **Others.** The choice for a system didn't use its own results. | The plain average of all runs. |
| **The two rivals,** because their first results differed. | Let every run of A play every run of B. Draws don't count: (wins - losses) / (wins + losses). |
| **A system's own failure** ("failed tasks get one more try"). | Only the first try. No repair exists. |
| **The totals.** The two were close, or a score looked bad. | No formula repairs this. Run every task of both systems once more, and show the old and the new result side by side. |

```
python points.py gap example/disputed_tasks_run_again.csv --a "model A / harness 1" --b "model B / harness 1" --chosen-by disagreement
```

```
5 tasks, 3 of them run again
  first runs only                      model A / harness 1 leads by   1.00 tasks =  20.00 points
  plain average of all runs            model A / harness 1 leads by   0.33 tasks =   6.67 points
  to report (disagreement chose)       model A / harness 1 leads by   0.60 tasks =  12.00 points
  Right only if these tasks would have been run again whatever the totals were. If a close result was the reason: --chosen-by totals
```

If you still have to choose, `python points.py plan runs.csv --extra 0.5` writes a list of reruns that keeps plain averages right: each system gets its reruns on the tasks on which the *other* systems were split. `python points.py repeat runs.csv` draws random runs to repeat, 400 if you don't say otherwise. They show how much of an average gap is luck. Small boards with small gains need more: `board` says what 400 would show on yours.

## If you run a leaderboard

1. Print next to every harness gain: the number J of models it was shown on, the board's beta, and the part of the gain that another model can expect.
2. Give the next run to another model, not to a repeat.
3. Decide about reruns before you look at the totals, and write down who chose the tasks.
4. Use the table above for tasks that were run again.
5. Two totals were close, or one looked bad? Run every task once more, and show both results side by side.
6. Retry an error only if the system can't have caused it.

## The whole idea in a few lines

```python
def beta(score):                                        # score[model, harness]: share of solved tasks
    models, harnesses = score.shape
    common = seen = 0
    for h, g in combinations(range(harnesses), 2):
        gain = score[:, h] - score[:, g]                # one swap of two harnesses, one gain per model
        products = np.outer(gain, gain)
        squares = np.trace(products)                    # a gain times itself holds its own luck
        seen += squares / models
        common += (products.sum() - squares) / (models * (models - 1))      # two models: luck cancels
    return common / seen
```

Two models have nothing in common but the harness, so the product of their gains is free of luck on average. That's why one run per task is enough.

And this is the rule: the average gain that was seen on J models is a better forecast for another model than "no gain" exactly if **beta > 1/(J + 1)**. For one model that means one half, for four models one fifth. The best forecast is always the part J·beta / (1 + (J - 1)·beta) of the average.

## Results

We fixed 22 marks before we opened the results. 5 were missed and 1 couldn't be decided ([marks for the boards](exam/MARKS_BOARDS.md), [marks for the reruns](exam/MARKS_RERUNS.md), outcomes in the paper).

| | |
|---|---|
| Exam board (22 harnesses, 5 models, 62 tasks, 4 runs) | beta = 0.44, 95% range 0.25 to 0.65 for other harnesses with the same models and tasks. Without luck 0.63 |
| Forecast for a hidden model from one known model | error 1.13 if you believe the full gain, 0.82 with the discount, 1 if you expect nothing |
| Four models run once, or one model run four times? | four models: error 0.775 against 0.824 |
| All 16 boards | mean beta 0.23, below one half on 12. Most boards are small: about 10 would look like that even if exactly half arrived everywhere |
| A discount without a board of the same kind (the mean beta of the other 15 boards) | error 0.96, so hardly better than expecting nothing |
| The 5 boards on which harnesses differ by 10 points or more | mean beta 0.61. On the other 11 it's 0.06 |
| Disputed tasks run again, four lists | gaps with the repair: 1.00 to 1.01 of the right size, with plain averages 0.76 to 0.87 |
| One more try for failed tasks, four lists | adds 6 to 8 points to the ten best systems, and not the same to everyone |
| Everything run again because the totals were at most one task apart, four lists | the average of both runs shows 0.52 to 0.55 of the gap, the repair for disagreements only 0.16 to 0.20 |

These came after the exam: the last row, the rows about the 5 boards and about the discount without a board, and the comparison with "exactly half". All numbers are in [results/](results/).

On Terminal-Bench 2.0 the tool gives the full gain of one model an error of 1.25, and the paper's Table 4 says 1.38: the table hides real models, the tool uses the formula 2(1 - beta), and on boards with holes the two differ.

## What it can't do

- **It can't tell luck from a special fit if every task was run once.** Nobody can, and the paper proves it. The tool gives an upper limit for luck instead.
- **Beta belongs to a board**, to its models, harnesses and tasks. With few harnesses it's very uncertain. The range on our best board goes from 0.25 to 0.65, and that is only for other harnesses. For new models and tasks, about 0.1 to 0.8 is possible.
- **It's an average over all swaps.** A harness that somebody advertises is usually the winner of a selection, and then less may arrive.
- **It hasn't been tested on a truly new model.** The hidden models were run by the same people on the same tasks as the known ones.
- **The repair for disputed tasks isn't a bargain.** It gives gaps the right size. Repeating everything evenly removes about as much luck for the same price.
- **It has no formula for a rerun that the totals started.** It shows both runs instead.
- **No rule repairs the winner.** Whoever led the first run looks too good afterward.

## What was known before

- On a complete board, beta is the intraclass correlation ICC(3,1) of [Shrout and Fleiss, 1979](https://doi.org/10.1037/0033-2909.86.2.420). The discount is the Spearman-Brown formula, and the comparison of another model with a repeat is a "decision study" of generalizability theory.
- Averaging the first look over all histories that fit the final data is an idea of the 1940s. [Whitehead, Desai and Jaki, 2020](https://doi.org/10.1002/sim.8497) use it for drug trials.
- Testing only the disputed cases again is called discrepant analysis in medicine, and its bias was debated there in the 1990s ([Hadgu, 1996](https://doi.org/10.1016/s0140-6736(96)05122-7), [Green, Black and Johnson, 1998](https://doi.org/10.1128/jcm.36.2.375-381.1998)).
- Who earns the points of an agent, the model or the harness: [2610.00651](https://arxiv.org/abs/2610.00651) with generalizability theory, [2611.41619](https://arxiv.org/abs/2611.41619) with item response theory.
- How many places of a leaderboard are real: [2609.32211](https://arxiv.org/abs/2609.32211), [2611.13541](https://arxiv.org/abs/2611.13541), [2609.17394](https://arxiv.org/abs/2609.17394), [2612.04061](https://arxiv.org/abs/2612.04061).

What we haven't found elsewhere: the rule beta > 1/(J + 1) for believing a harness gain, the exact limits of a board that was run once, the short formula for disputed tasks, and these measurements. If you know an earlier source, please open an issue, and we'll name it here.

## Files

| | |
|---|---|
| `points.py` | the tool, one file, needs only numpy |
| `tests/test_points.py` | 28 tests, about ten seconds: `python tests/test_points.py`. Small worlds are counted out completely, and the advice of the tool is compared with the paper on 14 boards |
| `example/` | a public board with one run per task, and a tiny made-up table with reruns |
| `data/boards.npz` | 14 public boards as counts, with their [sources and licenses](data/SOURCES.md) |
| `results/` | every number behind the tables |
| `exam/` | the marks, word for word as they were fixed, and the [programs whose fingerprints they name](exam/README.md) |
| `paper/points.pdf` | the paper (a draft) |

A board from `data/` in Python: `Z = numpy.load("data/boards.npz")`, then `points.arrival(Z["hal_gaia_passes"], Z["hal_gaia_runs"], 3)`.

## Who made this

Edgar Uribe, independent researcher. Part of [weight-lab](https://edgaruribe369.github.io/weight-lab/). The paper is a draft and hasn't been submitted. **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do. The most useful thing you can send is a board with ten or more harnesses, three or more models and repeated runs.

## License

Programs: [Apache License 2.0](LICENSE). Texts, figures, papers and result files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables of other people keep their own licenses, see [data/SOURCES.md](data/SOURCES.md). The numbers for ArXivMath in `results/reruns_four_lists.json` and `results/after_the_exam.json` are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), like the data they come from.

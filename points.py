#!/usr/bin/env python3
"""points: how much of a harness gain arrives on the next model, and which reruns may count. Needs only numpy.

  python points.py board  runs.csv                                     read a leaderboard
  python points.py repeat runs.csv --n 400                             draw random runs to repeat (they show the luck)
  python points.py plan   runs.csv --extra 0.5                         reruns that keep plain averages right: the OTHERS choose the tasks
  python points.py gap    runs.csv --a "M / H" --b "M / H" --chosen-by others | disagreement | failures | totals

runs.csv has one line per run and the columns  model,harness,task,run,solved  (solved: 0 or 1, or False or True; the lowest run number is the first run).
A "gain" is what one model wins in score when harness h is swapped for harness g. The theorems are in paper/points.pdf."""
import argparse
import csv
import io
import sys
from itertools import combinations

import numpy as np


# ---------------------------------------------------------------- reading

def read(path):
    """passes, runs: arrays (models, harnesses, tasks); first: result of the first run (nan where nothing was run)"""
    cell, words = {}, {"true": 1, "false": 0}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:      # with or without the mark that Excel puts in front
            table = csv.DictReader(io.StringIO(f.read(), newline=""))
    except OSError as e:
        sys.exit(f"Cannot open {path}: {e.strerror}.")
    except UnicodeDecodeError:
        sys.exit(f"{path} is not in UTF-8. Excel calls this format \"CSV UTF-8\".")
    missing = [c for c in ("model", "harness", "task", "solved") if c not in (table.fieldnames or [])]
    if missing:
        sys.exit(f"{path} has no column {' and no column '.join(missing)}. The first line has to be: model,harness,task,run,solved")

    def number(text):
        try:
            return float(text)
        except ValueError:
            return float("nan")
    for n, r in enumerate(table, 2):
        s = (r["solved"] or "").strip().lower()
        solved, run = number(words.get(s, s)), number(r.get("run") or 0)
        if solved not in (0, 1):
            sys.exit(f"Line {n} of {path}: the column solved needs 0 or 1, and it says {r['solved']!r}. "
                     "Every line is one run. If a run has no result, write 0 if the system may have caused that, and leave the line out if not.")
        if not np.isfinite(run):
            sys.exit(f"Line {n} of {path}: the column run needs a number, and it says {r['run']!r}.")
        cell.setdefault((r["model"], r["harness"], r["task"]), []).append((run, solved))
    if not cell:
        sys.exit(f"{path} has no runs.")
    names = [sorted({k[i] for k in cell}) for i in range(3)]
    where = [{x: i for i, x in enumerate(v)} for v in names]
    passes = np.zeros([len(v) for v in names])
    runs, first = passes.copy(), np.full(passes.shape, np.nan)
    for k, v in cell.items():
        i = tuple(w[x] for w, x in zip(where, k))
        v.sort(key=lambda q: q[0])
        passes[i], runs[i], first[i] = sum(q[1] for q in v), len(v), v[0][1]
    return passes, runs, first, names


# ---------------------------------------------------------------- one board: what arrives

def swaps(passes, runs, min_models=2, cover=0.8):
    """One line per swap of two harnesses that at least `min_models` models share.
    A model counts if it has runs in both harnesses on at least `cover` of the tasks; used are the tasks that all of these models share.
      common   : mean product of the gains of two DIFFERENT models   (free of luck, even with one run per task)
      seen     : mean squared gain                                   (contains luck)
      luck     : the part of `seen` that is luck                     (nan if nothing was repeated)
      repeated : share of the places that were run more than once
    and the first three task by task (common_t, seen_t, luck_t). In `luck`, a place that was run once counts with the mean p(1-p) of the repeated places."""
    M, H, T = passes.shape
    p, again = np.divide(passes, runs, out=np.full(passes.shape, np.nan), where=runs > 0), runs > 1
    v = np.divide(p * (1 - p) * runs, runs - 1, out=np.full(passes.shape, np.nan), where=again)     # unbiased for p(1-p)
    v = np.where(again, v, v[again].mean() if again.any() else np.nan) / np.maximum(runs, 1)
    out = []
    for h, g in combinations(range(H), 2):
        both = (runs[:, h] > 0) & (runs[:, g] > 0)
        m = np.flatnonzero(both.sum(1) >= cover * T)
        if len(m) < min_models:
            continue
        t = both[m].all(0)
        if t.sum() < 0.5 * T:
            continue
        d = p[m, h][:, t] - p[m, g][:, t]                       # gain of every model on every task
        w = (v[m, h][:, t] + v[m, g][:, t]).mean()
        J, other = len(m), ~np.eye(len(m), dtype=bool)
        G = d.mean(1)
        out.append(dict(h=h, g=g, models=m, shared=t, tasks=int(t.sum()), gains=G, common=np.outer(G, G)[other].mean(), seen=(G ** 2).mean(), luck=w / t.sum(),
                        common_t=((d.sum(0) ** 2 - (d ** 2).sum(0)) / (J * (J - 1))).mean(), seen_t=(d ** 2).mean(), luck_t=w,
                        repeated=(again[m, h][:, t].mean() + again[m, g][:, t].mean()) / 2))
    return out


def arrival(passes, runs, min_models=2):
    """beta = common / seen: the share of a gain that arrives on the next model. Every swap has the same weight.
    Luck and what depends on it are nan unless nine tenths of the places were run more than once. With fewer, see `luck_from_repeats`."""
    s = swaps(passes, runs, min_models)
    if not s:
        return None
    a = {k: float(np.mean([x[k] for x in s])) for k in ("common", "seen", "common_t", "seen_t", "tasks")}
    for k in ("luck", "luck_t"):
        a[k] = float(np.mean([x[k] for x in s])) if np.mean([x["repeated"] for x in s]) >= 0.9 else float("nan")
    a.update(swaps=len(s), beta=a["common"] / a["seen"] if a["seen"] > 0 else float("nan"), typical=100 * a["seen"] ** 0.5)
    true = a["seen"] - a["luck"]
    a.update(luck_share=a["luck"] / a["seen"] if a["seen"] > 0 else float("nan"), portability=a["common"] / true if true > 0 else float("nan"), typical_true=100 * max(true, 0) ** 0.5 if np.isfinite(true) else float("nan"))
    return a


def forecast(beta, J):
    """The average gain seen on J models, used for another model: best multiplier, its squared error, error of the full average ("no gain" = 1).
    If the share is not above zero, expect nothing. (Without this case the formula gives large multipliers for beta < -1/(J-1).)"""
    b = J * beta / (1 + (J - 1) * beta) if beta > 0 else 0.0
    return b, 1 - 2 * b * beta + b * b * (1 + (J - 1) * beta) / J, (1 + 1 / J) * (1 - beta)


def explained(P, luck1, J, R):
    """Share of the TRUE squared gain that a forecast from J models with R runs each explains. luck1: luck of one run / true squared gain."""
    return P * P / ((1 - P) / J + P + luck1 / (J * R)) if P > 0 else 0.0


def weights(passes, runs, min_models=2):
    """How much the luck p(1-p) of every place counts in the mean squared gain if the place is run once. On a complete board the weights are equal."""
    s, u = swaps(passes, runs, min_models), np.zeros(passes.shape)
    for x in s:
        for h in (x["h"], x["g"]):
            u[np.ix_(x["models"], [h], np.flatnonzero(x["shared"]))] += 1 / (len(s) * len(x["models"]) * x["tasks"] ** 2)
    return u


def luck_from_repeats(passes, runs, min_models=2):
    """For boards on which only some runs were repeated, drawn by lot. Returns the number of repeated places, the share of luck in a seen
    squared gain, and its standard error. The error covers the lot and the luck of the repeats, not the errors of the gains themselves."""
    u = weights(passes, runs, min_models)
    again = (runs > 1) & (u > 0)
    if not again.any():
        return 0, float("nan"), float("nan")
    n, p, w = runs[again], passes[again] / runs[again], u[again] / u[again].sum()
    v = p * (1 - p) * n / (n - 1)                               # unbiased for p(1-p)
    mean = (w * v).sum()
    scale = (u[u > 0] / runs[u > 0]).sum() / arrival(passes, runs, min_models)["seen"]
    return int(again.sum()), float(mean * scale), float(((w * (v - mean)) ** 2).sum() ** 0.5 * scale)


def repeats_would_show(passes, runs, n=400, min_models=2):
    """Two standard errors of that share if n random runs are repeated (at most, whatever the chances are)"""
    u = weights(passes, runs, min_models)
    return float((u[u > 0] / runs[u > 0]).sum() / 2 / n ** 0.5 / arrival(passes, runs, min_models)["seen"])


def leave_one_out(f, n):
    """jackknife error of f(mask) over n models, harnesses or tasks"""
    v = []
    for i in range(n):
        x = f(np.arange(n) != i)
        if x is not None and np.isfinite(x):
            v.append(x)
    v = np.array(v)
    return float(np.sqrt((len(v) - 1) / len(v) * ((v - v.mean()) ** 2).sum())) if len(v) > 2 else float("nan")


def flips(passes, runs):
    """How often two single runs on the same task disagree: the same pair again, another harness, another model, both; and who is behind it."""
    a, b = arrival(passes, runs), arrival(passes.transpose(1, 0, 2), runs.transpose(1, 0, 2))
    if a is None or b is None:
        return None
    many = runs > 1
    p = passes[many] / runs[many]
    luck = 2 * float(np.mean(p * (1 - p) * runs[many] / (runs[many] - 1))) if many.any() else float("nan")
    pair = ((a["seen_t"] - a["luck_t"] - a["common_t"]) + (b["seen_t"] - b["luck_t"] - b["common_t"])) / 2
    harness, model = a["common_t"], b["common_t"]
    both = harness + model + pair + luck
    return dict(again=luck, other_harness=harness + pair + luck, other_model=model + pair + luck, both=both, model=model / both, harness=harness / both, pair=pair / both, luck=luck / both)


def ceiling(passes, runs, folds=10):
    """The most that luck can be on a board that was run once. Every run is forecast from OTHER runs (same task, same model, same harness, same pair
    on other tasks); the mean squared error of any such forecast is at least the mean of p(1-p). Returns the error per run."""
    M, H, T = passes.shape
    p = np.divide(passes, runs, out=np.zeros(passes.shape), where=runs > 0)
    ran = runs > 0
    use = ran.mean(2) >= 0.5

    def others(axis):
        num, den = p.sum(axis, keepdims=True) - p, ran.sum(axis, keepdims=True) - ran
        return np.divide(num, den, out=np.full(p.shape, np.nan), where=den > 0)
    task = others((0, 1))
    parts = [task] + [np.where(np.isfinite(x), x, task) for x in (others(1), others(0))]
    err, fold = np.full(p.shape, np.nan), np.arange(T) % folds
    good = ran & np.isfinite(task) & use[:, :, None]
    for f in range(folds):
        train, test = good & (fold != f), good & (fold == f)
        if not test.any():
            continue
        kept = ran & (fold != f)
        own = np.divide((p * kept).sum(2), kept.sum(2), out=np.zeros((M, H)), where=kept.sum(2) > 0)[:, :, None] * np.ones(T)
        A, B = (np.stack([np.ones(int(q.sum()))] + [x[q] for x in parts + [own]], 1) for q in (train, test))
        w = np.linalg.solve(A.T @ A + 0.01 * np.eye(A.shape[1]), A.T @ p[train])
        q = np.clip(B @ w, 0, 1)
        err[test] = p[test] * (1 - q) ** 2 + (1 - p[test]) * q ** 2
    return err


def luck_at_most(passes, runs, min_models=2):
    """largest share of the seen squared gain that can be luck, from `ceiling`"""
    e = ceiling(passes, runs) / np.maximum(runs, 1)
    s = swaps(passes, runs, min_models)
    cap = np.mean([np.nanmean((e[x["models"], x["h"]] + e[x["models"], x["g"]])[:, x["shared"]]) / x["tasks"] for x in s])
    return float(min(cap / np.mean([x["seen"] for x in s]), 1.0))


# ---------------------------------------------------------------- reruns: what may be reported

def honest_gap(first_a, first_b, passes_a, passes_b, runs_a, runs_b, chosen_by):
    """Gap between two systems in tasks, given who chose the tasks that were run again.
    others       : the choice for a system did not use its own results. Plain averages.
    disagreement : a task was run again because the first runs of A and B differed. Every run of A plays every run of B, draws don't count.
    failures     : a system's own first result chose. Only the first try counts.
    Returns the gap task by task."""
    a, b = passes_a / runs_a, passes_b / runs_b
    if chosen_by == "others":
        return a - b
    if chosen_by == "failures":
        return first_a - first_b
    if chosen_by != "disagreement":
        raise ValueError("chosen_by must be others, disagreement or failures")
    wins, losses = a * (1 - b), b * (1 - a)
    differ = first_a != first_b
    if np.any(~differ & ((runs_a > 1) | (runs_b > 1))):
        raise ValueError("some tasks were run again although the first runs agreed: then disagreement was not the only reason")
    return np.divide(wins - losses, wins + losses, out=np.zeros(len(a)), where=differ)


def plan_by_others(first, extra, most=5, jury=15, seed=0):
    """How often to run every system (rows) on every task (columns) in all, if about `extra` more full runs are paid for.
    The reruns of a system go to the tasks on which the best `jury` OTHER systems were split in their first runs."""
    k, T = first.shape
    n, rng, total = np.ones((k, T), int), np.random.default_rng(seed), first.sum(1)
    for j in range(k):
        o = [s for s in np.argsort(-total, kind="stable") if s != j][:jury]
        s, q = first[o].sum(0), len(o)
        guess = (s + 0.5) * (q - s + 0.5) / ((q + 1) * (q + 2))                       # likely p(1-p) of this task
        step = np.arange(1, most)
        worth = guess[:, None] / (step * (step + 1))
        best = np.lexsort((rng.random(worth.size), -worth.ravel()))[:int(round(extra * T))]
        n[j] += np.bincount(best // (most - 1), minlength=T)
    return n


# ---------------------------------------------------------------- the program

def show_board(path):
    passes, runs, first, (models, harnesses, tasks) = read(path)
    least = 3 if swaps(passes, runs, 3) else 2                  # as in the paper: swaps that three models share, and two only if there are no others
    a = arrival(passes, runs, least)
    print(f"{len(models)} models, {len(harnesses)} harnesses, {len(tasks)} tasks, {runs[runs > 0].mean():.1f} runs per task")
    if a is None:
        sys.exit("No two models were run in the same two harnesses on the same tasks. On such a board model and harness cannot be told apart.")
    if a["seen"] == 0:
        sys.exit("No swap of two harnesses changed any score, so there is no gain that could arrive anywhere.")
    if np.ptp(runs[runs > 0]) > 0:
        print("Some tasks were run more often than others. What follows is right only if no system's own results decided about that.")

    def without(axis):
        def f(keep):
            if axis == 0 and keep.sum() < 2:
                return None                                     # one model alone shows no arrival
            x = arrival(np.compress(keep, passes, axis), np.compress(keep, runs, axis), min(least, int(keep.sum())) if axis == 0 else least)
            return None if x is None else x["beta"]
        return f
    em, eh = leave_one_out(without(0), len(models)), leave_one_out(without(1), len(harnesses))
    err = ", ".join(f"{x:.2f} for the choice of {n}" for x, n in ((em, "models"), (eh, "harnesses")) if np.isfinite(x))
    print(f"\nHOW MUCH OF A HARNESS GAIN ARRIVES ({a['swaps']} swap{'s' if a['swaps'] > 1 else ''} of two harnesses)")
    if a["swaps"] < 10:
        print("  So few harnesses give a hint and not a measurement.")
    print(f"  Swapping the harness typically moves the score of one model by {a['typical']:.1f} points.")
    print(f"  beta = {a['beta']:.2f}: the share that arrives on the next model" + (f" (standard error {err})" if err else ""))
    print("  For a model that was not tested ('no gain' has the error 1):")
    for J in (1, 2, 4, 8):
        b, e, full = forecast(a["beta"], J)
        print(f"    average gain of {J} model{'s' if J > 1 else ' '}: believe {b:.2f} of it (error {e:.2f}); the full gain has error {full:.2f}, {'worse than ignoring it' if full > 1 else 'better than ignoring it'}")
    m = arrival(passes.transpose(1, 0, 2), runs.transpose(1, 0, 2))
    if m:
        print(f"  The other way round: a gap between two models is typically {m['typical']:.1f} points, and {m['beta']:.2f} of it arrives in the next harness.")
    q = flips(passes, runs)
    print("\nLUCK OR A SPECIAL FIT?")
    if q and np.isfinite(q["both"]) and np.isfinite(a["luck"]):
        print(f"  Two single runs on the same task disagree: same pair again {100 * q['again']:.1f}%, other harness {100 * q['other_harness']:.1f}%, other model {100 * q['other_model']:.1f}%, both other {100 * q['both']:.1f}%")
        print(f"  Behind it: model {100 * q['model']:.0f}%, harness {100 * q['harness']:.0f}%, fit of the pair {100 * q['pair']:.0f}%, luck {100 * q['luck']:.0f}%")
        print(f"  Luck is {a['luck_share']:.2f} of a seen squared gain. Without luck, {a['portability']:.2f} of a gain is shared by the models.")
        return
    cap, (n, luck, e) = luck_at_most(passes, runs, least), luck_from_repeats(passes, runs, least)
    shared = lambda x: f"{min(a['beta'] / (1 - x), 1):.2f}" if x < 1 else "1.00"
    if n >= 30:
        low, high = max(luck - 2 * e, 0), min(luck + 2 * e, 1)
        print(f"  {n} places were run more than once. If they were drawn by lot, luck is {luck:.2f} of a seen squared gain ({low:.2f} to {high:.2f}).")
        if a["beta"] > 0:
            print(f"  Without luck, {shared(luck)} of a gain is shared by the models ({shared(low)} to {shared(high)}, from the uncertainty of the repeats alone).")
    else:
        print("  Too few runs were repeated, so nobody can tell the two apart here.")
    print(f"  Luck is at most {cap:.2f} of a seen squared gain" + (f". Without luck, between {a['beta']:.2f} and {shared(cap)} of a gain is shared by the models." if cap < 1 and a["beta"] > 0 else "."))
    if n < 30:
        places = int((runs > 0).sum())
        n = min(400, places)
        x, need = repeats_would_show(passes, runs, n, least), int(np.ceil(4 * (repeats_would_show(passes, runs, 400, least) / 0.1) ** 2)) * 100
        print(f"  {n} repeats of random runs would show this share {f'to within {x:.2f}' if x < 1 else 'not at all'} on this board: python points.py repeat " + path)
        if x > 0.1:
            print("  To know it to within 0.10 takes " + (f"about {need} repeats." if need < places else f"more than one repeat of all {places} runs. Run everything again, more than once."))


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = P.add_subparsers(dest="do", required=True)
    for name in ("board", "repeat", "plan", "gap"):
        S.add_parser(name).add_argument("file")
    S.choices["repeat"].add_argument("--n", type=int, default=400)
    S.choices["repeat"].add_argument("--seed", type=int, default=0)
    S.choices["plan"].add_argument("--extra", type=float, default=0.5, help="price in full runs, 0.5 = half as many runs again")
    S.choices["gap"].add_argument("--a", required=True, help='"model / harness"')
    S.choices["gap"].add_argument("--b", required=True, help='"model / harness"')
    S.choices["gap"].add_argument("--chosen-by", required=True, choices=("others", "disagreement", "failures", "totals"))
    o = P.parse_args()
    if o.do == "board":
        return show_board(o.file)
    passes, runs, first, (models, harnesses, tasks) = read(o.file)
    out = csv.writer(sys.stdout)
    if o.do == "repeat":                                        # random places, whatever the first result was
        spots = np.argwhere(runs > 0)
        out.writerow(["model", "harness", "task"])
        for m, h, t in spots[np.random.default_rng(o.seed).choice(len(spots), min(o.n, len(spots)), replace=False)]:
            out.writerow([models[m], harnesses[h], tasks[t]])
    if o.do == "plan":
        ran = [(m, h) for m in range(len(models)) for h in range(len(harnesses)) if (runs[m, h] > 0).all()]
        if len(ran) < 3:
            sys.exit("This needs at least three systems that ran every task.")
        n = plan_by_others(np.array([first[i] for i in ran]), o.extra)
        out.writerow(["model", "harness", "task", "more_runs"])
        for (m, h), row in zip(ran, n):
            for t in np.flatnonzero(row > 1):
                out.writerow([models[m], harnesses[h], tasks[t], row[t] - 1])
    if o.do == "gap":
        def find(s):
            m, _, h = (x.strip() for x in s.rpartition("/"))
            if m not in models or h not in harnesses:
                sys.exit(f"{s!r} is not in the table. Write it as \"model / harness\". Models: {', '.join(models)}. Harnesses: {', '.join(harnesses)}.")
            return models.index(m), harnesses.index(h)
        a, b = find(o.a), find(o.b)
        t = (runs[a] > 0) & (runs[b] > 0)
        x = [q[t] for q in (first[a], first[b], passes[a], passes[b], runs[a], runs[b])]
        start, plain, whole = x[0] - x[1], x[2] / x[4] - x[3] / x[5], bool(((x[4] > 1) & (x[5] > 1)).all())
        print(f"{int(t.sum())} tasks, {int(((x[4] > 1) | (x[5] > 1)).sum())} of them run again")
        if o.chosen_by == "totals":
            new = (x[2] - x[0]) / np.maximum(x[4] - 1, 1) - (x[3] - x[1]) / np.maximum(x[5] - 1, 1)
            lines = [("first runs only", start)] + [("new runs only", new)] * whole
            note = "Show both lines side by side, and don't average them." if whole else "No formula repairs this. Run every task of both systems once more, and show the old and the new result side by side."
        else:
            lines = [("first runs only", start), ("plain average of all runs", plain), (f"to report ({o.chosen_by} chose)", honest_gap(*x, o.chosen_by))]
            note = "Right only if these tasks would have been run again whatever the totals were. If a close result was the reason: --chosen-by totals" if o.chosen_by == "disagreement" else ""
        for name, g in lines:
            print(f"  {name:36s} {o.a} leads by {round(g.sum(), 2) + 0.0:6.2f} tasks = {round(100 * g.mean(), 2) + 0.0:6.2f} points")
        if note:
            print("  " + note)


if __name__ == "__main__":
    main()

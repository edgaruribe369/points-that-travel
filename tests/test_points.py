"""Tests without any download, about ten seconds: python tests/test_points.py
Small worlds are counted out completely with exact fractions, so "unbiased" is checked and not only simulated."""
import contextlib
import functools
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from fractions import Fraction as F
from itertools import combinations, product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
sys.path.insert(0, TOP)
import points as P  # noqa: E402

rng = np.random.default_rng(0)


def test_free_with_one_run():
    """common and seen have the right mean when every task is run once: all 256 boards of a 2 x 2 x 2 world"""
    for _ in range(5):
        p = rng.integers(0, 11, (2, 2, 2)) / 10
        common = seen = 0.0
        for x in product((0, 1), repeat=8):
            x = np.array(x, float).reshape(2, 2, 2)
            w = np.prod(np.where(x == 1, p, 1 - p))
            if w:
                s = P.swaps(x, np.ones_like(x))[0]
                common, seen = common + w * s["common"], seen + w * s["seen"]
        G = p[:, 0].mean(1) - p[:, 1].mean(1)
        luck = (p * (1 - p)).sum() / 2 / 4
        assert abs(common - G[0] * G[1]) < 1e-12 and abs(seen - (G ** 2).mean() - luck) < 1e-12


def test_luck_with_two_runs():
    """with two runs the luck is found without bias as well"""
    p = np.array([[[0.3], [0.9]], [[0.5], [0.2]]])
    luck = common = seen = 0.0
    for n in product((0, 1, 2), repeat=4):
        n = np.array(n, float).reshape(2, 2, 1)
        w = np.prod(np.where(n == 1, 2, 1) * p ** n * (1 - p) ** (2 - n))
        s = P.swaps(n, np.full(n.shape, 2.0))[0]
        luck, common, seen = luck + w * s["luck"], common + w * s["common"], seen + w * s["seen"]
    G = p[:, 0, 0] - p[:, 1, 0]
    assert abs(luck - (p * (1 - p)).sum() / 2 / 2) < 1e-12 and abs(common - G[0] * G[1]) < 1e-12 and abs(seen - luck - (G ** 2).mean()) < 1e-12


def test_beta_is_the_intraclass_correlation():
    x = rng.binomial(3, rng.random((4, 6, 30))).astype(float)
    S = x.mean(2) / 3
    m, h = S.shape
    g, r, c = S.mean(), S.mean(1, keepdims=True), S.mean(0, keepdims=True)
    a, e = m * ((c - g) ** 2).sum() / (h - 1), ((S - r - c + g) ** 2).sum() / ((m - 1) * (h - 1))
    assert abs(P.arrival(x, np.full(x.shape, 3.0))["beta"] - (a - e) / (a + (m - 1) * e)) < 1e-12


def test_forecast_and_the_rule():
    """error of a forecast from J models: formula against counting every hidden model and every choice of the others"""
    for _ in range(20):
        M, H = 5, 4
        S = rng.normal(0, 1, H)[None] * rng.random() + rng.normal(0, 1, (M, H)) * rng.random()
        x = np.clip(S, -3, 3)[:, :, None] / 10 + 0.5
        beta = P.arrival(x, np.ones(x.shape))["beta"]
        i, j = np.triu_indices(H, 1)
        G = S[:, i] - S[:, j] if np.abs(S).max() <= 3 else np.clip(S, -3, 3)[:, i] - np.clip(S, -3, 3)[:, j]
        for J in range(1, M):
            b, e, full = P.forecast(beta, J)
            err = np.array([[((G[q] - k * G[list(U)].mean(0)) ** 2).mean() for k in (b, 1.0, b + 0.01, b - 0.01)] for q in range(M) for U in combinations([u for u in range(M) if u != q], J)]).mean(0) / (G ** 2).mean()
            assert abs(err[0] - e) < 1e-9 and abs(err[1] - full) < 1e-9 and (b == 0 or min(err[2:]) > err[0])
            assert (full < 1) == (beta > 1 / (J + 1))


def test_four_percentages():
    """model, harness, pair and luck from four rates; the parts add up and the pair part is half the mean squared difference of gains"""
    p = rng.random((3, 4, 5))
    runs = np.full(p.shape, 1e9)
    q = P.flips(p * runs, runs)
    d = lambda a, b: a * (1 - b) + b * (1 - a)
    M, H = range(3), range(4)
    both = np.mean([d(p[m, h], p[n, g]).mean() for m in M for n in M if n != m for h in H for g in H if g != h])
    harness = np.mean([d(p[m, h], p[m, g]).mean() for m in M for h in H for g in H if g != h])
    model = np.mean([d(p[m, h], p[n, h]).mean() for m in M for n in M if n != m for h in H])
    again = 2 * (p * (1 - p)).mean()
    assert np.allclose([q["both"], q["other_harness"], q["other_model"], q["again"]], [both, harness, model, again], atol=1e-6)
    pair = np.mean([((p[m, h] - p[m, g] - p[n, h] + p[n, g]) ** 2).mean() / 2 for m, n in combinations(M, 2) for h, g in combinations(H, 2)])
    assert abs(q["pair"] * q["both"] - pair) < 1e-6 and abs(q["model"] + q["harness"] + q["pair"] + q["luck"] - 1) < 1e-12


def test_ceiling_is_above_the_luck():
    p = 1 / (1 + np.exp(-(rng.normal(0, 2, 60) + rng.normal(0, 0.5, (6, 5, 1)))))
    v = [np.nanmean(P.ceiling(rng.binomial(1, p).astype(float), np.ones(p.shape))) for _ in range(20)]
    assert np.mean(v) > (p * (1 - p)).mean()


def gap(xa, xb, na, nb, N, who):
    f = lambda v: np.array([v], float)
    return P.honest_gap(f(xa), f(xb), f(na), f(nb), f(N), f(N), who)[0]


def test_repair_is_unbiased():
    """disagreement chose: all run tables counted out, N = 2 and 3; the plain average keeps only the share (1 + (N-1)w)/N"""
    for N in (2, 3):
        for p, q in ((F(1, 5), F(7, 10)), (F(9, 10), F(4, 5)), (F(1, 2), F(1, 2))):
            honest = plain = F(0)
            for t in product((0, 1), repeat=2 * N):
                a, b = t[:N], t[N:]
                w = F(1)
                for x in a:
                    w *= p if x else 1 - p
                for x in b:
                    w *= q if x else 1 - q
                if a[0] != b[0]:
                    honest += w * F(gap(a[0], b[0], sum(a), sum(b), N, "disagreement")).limit_denominator(10 ** 6)
                    plain += w * (F(sum(a), N) - F(sum(b), N))
            w = p * (1 - q) + q * (1 - p)
            assert honest == p - q and plain == (p - q) * (1 + (N - 1) * w) / N


def test_worked_example():
    assert abs(gap(1, 0, 2, 1, 3, "disagreement") - 0.6) < 1e-12        # A pass, fail, pass; B fail, fail, pass
    assert abs(gap(1, 0, 2, 1, 3, "others") - 1 / 3) < 1e-12 and gap(1, 0, 2, 1, 3, "failures") == 1


def test_wrong_use_is_refused():
    try:
        P.honest_gap(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([2.0]), np.array([2.0]), np.array([2.0]), "disagreement")
    except ValueError:
        return
    raise AssertionError("a rerun without a disagreement must be refused")


def test_plan_by_others_is_blind_to_the_own_results():
    first = rng.binomial(1, 0.5, (6, 40)).astype(float)
    n = P.plan_by_others(first, 0.5)
    changed = first.copy()
    same_total = rng.permutation(40)
    changed[2] = first[2][same_total]                                        # system 2 gets other results with the same total
    m = P.plan_by_others(changed, 0.5)
    assert (n[2] == m[2]).all() and (n.sum(1) == 60).all() and (n >= 1).all()


def test_program():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        base, harness = rng.normal(0, 1.5, 40), rng.normal(0, 1, 4)
        with open(f, "w") as o:
            o.write("model,harness,task,run,solved\n")
            for m, h, t, r in product(range(4), range(4), range(40), range(2)):
                o.write(f"model {m},harness {h},task {t},{r + 1},{int(rng.random() < 1 / (1 + np.exp(-base[t] - harness[h] - m / 4)))}\n")
        run = lambda *a: subprocess.run([sys.executable, os.path.join(TOP, "points.py"), *a], capture_output=True, text=True)
        a = run("board", f)
        assert a.returncode == 0 and "beta =" in a.stdout and "luck" in a.stdout, a.stderr
        assert len(run("repeat", f, "--n", "50").stdout.split("\n")) == 52
        assert "more_runs" in run("plan", f).stdout
        assert "to report" in run("gap", f, "--a", "model 0 / harness 1", "--b", "model 1 / harness 1", "--chosen-by", "others").stdout



# ---- advice. A draft of the tool told its user to believe 2, 7 and 10 times the gain on three public boards: one test for each, and one for all fourteen.

BOARDS = {"terminal_bench_2": "Terminal-Bench 2.0 (practice board)", "harnesstax_60_tasks": "HarnessTax, 60 tasks", "harnesstax_terminal_bench_4": "HarnessTax, Terminal-Bench 4",
          "harnesstax_science": "HarnessTax, science", "harness_buy_45_hard_tasks": "Harness Buy, 45 hard tasks", "harness_buy_447_tasks": "Harness Buy, 447 tasks", "pairing": "Pairing",
          "harbor_index": "Harbor Index", "hal_scicode": "HAL SciCode", "hal_gaia": "HAL GAIA", "hal_taubench_airline": "HAL tau-bench airline", "hal_corebench_hard": "HAL CORE-Bench hard",
          "hal_online_mind2web": "HAL Online-Mind2Web", "hal_scienceagentbench": "HAL ScienceAgentBench"}


def table(f, passes, runs):
    with open(f, "w") as o:
        o.write("model,harness,task,run,solved\n")
        for m, h, t in np.argwhere(runs > 0):
            o.writelines(f"m{m:02d},h{h:02d},t{t:03d},{r + 1},{int(r < passes[m, h, t])}\n" for r in range(int(runs[m, h, t])))


def board(passes, runs):
    """everything that `points.py board` prints"""
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as s:
        table(os.path.join(d, "runs.csv"), passes, runs)
        P.show_board(os.path.join(d, "runs.csv"))
    return s.getvalue()


@functools.lru_cache(maxsize=None)
def said(key):
    """what the tool prints about a public board"""
    with np.load(os.path.join(TOP, "data", "boards.npz")) as Z:
        return board(Z[key + "_passes"], Z[key + "_runs"])


def advice(key):
    """beta, and how much of the gain of 1, 2, 4 and 8 models the tool tells its user to believe"""
    s = said(key)
    return float(re.search(r"beta = (-?[\d.]+)", s)[1]), [float(x) for x in re.findall(r"believe (\S+) of it", s)]


def test_advice_on_core_bench():
    """It counted swaps that only two models share, found -0.28 instead of 0.51, and said: believe 2.37 times the average gain of eight models."""
    beta, believe = advice("hal_corebench_hard")
    assert beta == 0.51 and believe == sorted(believe) and 0.5 < believe[0] and believe[-1] < 1, (beta, believe)


def test_advice_on_harbor_index():
    """The share is below zero, so a gain on some models says nothing about the next. It said: believe 10.18 times the average gain of eight models."""
    beta, believe = advice("harbor_index")
    assert beta == -0.16 and believe == [0, 0, 0, 0], (beta, believe)


def test_advice_on_harnesstax_science():
    """The same, and it said: believe 7.14 times the average gain of eight models."""
    beta, believe = advice("harnesstax_science")
    assert beta == -0.17 and believe == [0, 0, 0, 0], (beta, believe)


def test_advice_on_all_boards_is_that_of_the_paper():
    with open(os.path.join(TOP, "results", "boards.json")) as f:
        paper = {x["board"]: x["arrival_of_a_harness_gain"] for x in json.load(f)["boards"]}
    for key, name in BOARDS.items():
        beta, believe = advice(key)
        assert abs(beta - paper[name]) < 0.0051 and np.allclose(believe, [P.forecast(paper[name], J)[0] for J in (1, 2, 4, 8)], atol=0.0051), (name, beta, believe)


def test_luck_on_all_boards_is_that_of_the_paper():
    """The paper once left out the places that were run only once, and had 0.47 for a board on which the tool said 0.53."""
    with open(os.path.join(TOP, "results", "boards.json")) as f:
        paper = {x["board"]: x["luck_share_measured"] for x in json.load(f)["boards"]}
    found = {key: float(re.search(r"[Ll]uck is (\d\.\d\d) of a seen", said(key))[1]) for key, name in BOARDS.items() if paper[name] is not None}
    assert len(found) == 3 and all(abs(v - paper[BOARDS[key]]) < 0.0051 for key, v in found.items()), found


def test_nobody_is_told_to_believe_more_than_the_gain():
    for beta in np.linspace(-1, 1, 201):
        for J in range(1, 31):
            b, e, _ = P.forecast(beta, J)
            assert 0 <= b <= 1 + 1e-12 and e <= 1 + 1e-12 and (b == 0) == (beta <= 0)


def test_repeats_by_lot_show_the_luck():
    """a board with holes, run once, 150 places repeated: the share of luck comes out right on average, and so does its error"""
    p, ran = rng.random((4, 5, 40)), np.ones((4, 5, 40), bool)
    ran[0, 1] = ran[3, 4, :5] = False
    found, error, truth = [], [], []
    for _ in range(400):
        runs = ran.astype(float)
        spots = np.argwhere(ran)
        runs[tuple(spots[rng.choice(len(spots), 150, replace=False)].T)] = 2
        passes = rng.binomial(runs.astype(int), p).astype(float)
        n, luck, e = P.luck_from_repeats(passes, runs)
        u, seen = P.weights(passes, runs), P.arrival(passes, runs)["seen"]
        found.append(luck * seen)
        error.append(e * seen)
        truth.append((u[ran] * (p * (1 - p))[ran] / runs[ran]).sum())
        assert n <= 150
    d = np.array(found) - np.array(truth)
    assert abs(d.mean()) < 4 * d.std() / 20 and 0.85 < d.std() / np.mean(error) < 1.15, (d.mean(), d.std(), np.mean(error))
    twice = np.full(p.shape, 2.0)
    passes = rng.binomial(2, p).astype(float)
    assert abs(P.luck_from_repeats(passes, twice)[1] - P.arrival(passes, twice)["luck_share"]) < 1e-12          # everything repeated: the same number as before


def test_places_that_were_run_once_have_luck_too():
    """60 of 800 places run once, the others three times: the luck comes out right on average. Without these 60 it was too small by an eighth."""
    p, found, truth = rng.random((4, 5, 40)), [], []
    for _ in range(300):
        runs = np.full(p.shape, 3.0)
        runs.ravel()[rng.choice(runs.size, 60, replace=False)] = 1
        found.append(P.arrival(rng.binomial(runs.astype(int), p).astype(float), runs)["luck"])
        truth.append((P.weights(p, runs) * p * (1 - p) / runs).sum())
    d = np.array(found) - np.array(truth)
    assert abs(d.mean()) < 4 * d.std() / 300 ** 0.5 < 0.02 * np.mean(truth), (d.mean(), d.std(), np.mean(truth))


def test_board_uses_the_repeats():
    p = rng.random((4, 5, 40))
    runs = np.ones(p.shape)
    once = board(rng.binomial(1, p), runs)
    runs.ravel()[rng.choice(runs.size, 300, replace=False)] = 2
    more = board(rng.binomial(runs.astype(int), p), runs)
    assert "400 repeats of random runs would show" in once and "Some tasks were run more often" not in once
    assert "300 places were run more than once" in more and "Too few runs were repeated" not in more and "Some tasks were run more often" in more


def test_close_totals_get_no_formula():
    """a rerun because of the totals: no repaired gap, but both runs side by side"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        gap_ = lambda: subprocess.run([sys.executable, os.path.join(TOP, "points.py"), "gap", f, "--a", "m00 / h00", "--b", "m01 / h00", "--chosen-by", "totals"], capture_output=True, text=True).stdout
        runs = np.full((2, 1, 10), 2)
        table(f, rng.binomial(runs, 0.5), runs)
        s = gap_()
        assert "first runs only" in s and "new runs only" in s and "side by side" in s and "to report" not in s and "average of all" not in s, s
        runs[:, 0, 3:] = 1
        table(f, rng.binomial(runs, 0.5), runs)
        s = gap_()
        assert "new runs only" not in s and "No formula repairs this" in s and "to report" not in s, s


def test_reading():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        with open(f, "w") as o:
            o.write("model,harness,task,run,solved\na,x,1,2,False\na,x,1,1,True\na,x,2,1,0.0\na,x,3,1,1\n")
        passes, runs, first, _ = P.read(f)
        assert passes.tolist() == [[[1, 0, 1]]] and runs.tolist() == [[[2, 1, 1]]] and first.tolist() == [[[1, 0, 1]]]
        with open(f, "a") as o:
            o.write("a,x,4,1,maybe\n")
        try:
            P.read(f)
        except SystemExit as e:
            assert "Line 6" in str(e) and "maybe" in str(e)
        else:
            raise AssertionError("a result that is neither solved nor failed must be refused")


def refusal(line):
    """what the tool says about a table whose third line is wrong"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        with open(f, "w") as o:
            o.write("model,harness,task,run,solved\na,x,1,1,1\n" + line + "\n")
        try:
            P.read(f)
        except SystemExit as e:
            return str(e)
    raise AssertionError(line + " must be refused")


def test_nan_is_not_a_result():
    """It counted as failed, without a word."""
    s = refusal("a,x,2,1,nan")
    assert "Line 3" in s and "solved needs 0 or 1" in s and "'nan'" in s, s


def test_half_a_result_is_refused():
    """So did this."""
    s = refusal("a,x,2,1,0.5")
    assert "Line 3" in s and "solved needs 0 or 1" in s and "'0.5'" in s, s


def test_text_in_the_column_run_is_refused():
    """It ended in a bare Python error."""
    for text in ("first", "nan"):
        s = refusal(f"a,x,2,{text},1")
        assert "Line 3" in s and "run needs a number" in s and repr(text) in s, s


def test_table_from_excel():
    """Excel puts an invisible mark in front of a table in "CSV UTF-8", and the tool said that the column model was missing. Its older formats get a sentence."""
    text = "model,harness,task,run,solved\r\nmod\u00e8le,x,1,1,1\r\nmod\u00e8le,x,2,1,0\r\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        with open(f, "wb") as o:
            o.write(text.encode("utf-8-sig"))
        passes, _, _, names = P.read(f)
        assert passes.tolist() == [[[1, 0]]] and names == [["mod\u00e8le"], ["x"], ["1", "2"]]
        with open(f, "wb") as o:
            o.write(text.encode("cp1252"))
        try:
            P.read(f)
        except SystemExit as e:
            assert "CSV UTF-8" in str(e)
        else:
            raise AssertionError("a file that is not in UTF-8 must be refused")


def test_wrong_input_gets_a_sentence_and_no_crash():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "runs.csv")
        run = lambda *a: subprocess.run([sys.executable, os.path.join(TOP, "points.py"), *a], capture_output=True, text=True)
        pair = lambda a: ("gap", f, "--a", a, "--b", "A / x", "--chosen-by", "others")
        good = "model,harness,task,run,solved\nA,x,1,1,1\nA,y,1,1,1\nB,x,1,1,1\nB,y,1,1,1\n"
        for text, call, say in ((None, ("board", f), "Cannot open"), ("model,harness,task,run,solved\n", ("board", f), "has no runs"), ("model,harness,task,run,passed\nA,x,1,1,1\n", ("board", f), "no column solved"),
                                ("", ("board", f), "no column model"), (good, ("board", f), "no gain"), (good, pair("Z / x"), "is not in the table"), (good, pair("A"), "is not in the table")):
            if text is not None:
                with open(f, "w") as o:
                    o.write(text)
            q = run(*call)
            assert q.returncode == 1 and say in q.stderr and "Traceback" not in q.stderr and "Warning" not in q.stderr, (say, q.stderr)


def test_small_board_gets_no_impossible_number_of_repeats():
    p = rng.random((2, 2, 30))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                       # two models: nothing may be divided by zero on the way
        s = board(rng.binomial(1, p), np.ones(p.shape))
    assert "120 repeats of random runs" in s and "400" not in s, s


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok  ", name[5:].replace("_", " "))

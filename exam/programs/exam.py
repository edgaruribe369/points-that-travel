# The exam on public leaderboards with several runs per task (see marks.md).
# use: python exam.py NAME [NAME ...]      NAME: swe_py, swe_ml, tb20, arx0226+arx0326 (tables made by fetch.py) or toy:SEED[:SPREAD]
# Y[s,t,r] = pass/fail of system s on task t in run r. Every run gets its turn as "first run" (rotations), so nothing hangs on one order.
import sys, os, json
import numpy as np
from math import erf, sqrt
HERE = os.path.dirname(os.path.abspath(__file__)); Z95 = 1.959964

def load(name, R):
    if name.startswith("toy"):
        q = name.split(":"); g = np.random.default_rng(int(q[1])); k, n = 24, 110; sp = float(q[2]) if len(q) > 2 else 3.
        th = np.sort(g.normal(.6, .8, k))[::-1]; b = g.normal(0, sp, n); P = 1 / (1 + np.exp(-(th[:, None] - b + g.normal(0, .8, (k, n)))))
        return (g.random((k, n, R)) < P[..., None]).astype(float), [f"s{i}" for i in range(k)], P
    cell = {}; many = "+" in name
    for part in name.split("+"):
        d = np.load(os.path.join(HERE, "data", part + ".npz"))
        for s, t, r, v in zip(d["sys"], d["task"], d["run"], d["y"]): cell.setdefault((s, part + ":" + t if many else t), []).append((r, v))
    sy, ta = sorted({s for s, _ in cell}), sorted({t for _, t in cell})
    full = np.array([[len(cell.get((s, t), ())) >= R for t in ta] for s in sy])
    keep = full.all(1); sy = [s for s, q in zip(sy, keep) if q]; good = full[keep].all(0); ta = [t for t, q in zip(ta, good) if q]
    key = lambda r: (0, float(r), "") if r.replace(".", "", 1).isdigit() else (1, 0., r)
    Y = np.array([[[v for _, v in sorted(cell[s, t], key=lambda c: key(c[0]))[:R]] for t in ta] for s in sy])
    assert np.isin(Y, (0, 1)).all()
    return Y, sy, None

def disputes(x, a, N, I, J, group=False):
    """yellow rule: rerun only where the two differ (or, group=True, where the group is split); draws don't count.
    returns the unbiased gap per task, the unbiased estimate of its own noise, and which tasks were rerun"""
    A, B = a[I], a[J]
    if group: w = np.broadcast_to(1 - a.prod(0) - (1 - a).prod(0), A.shape); pick = np.broadcast_to(x.min(0) != x.max(0), A.shape)
    else: w = A * (1 - B) + B * (1 - A); pick = x[I] != x[J]
    with np.errstate(all="ignore"):
        e = np.where(pick, (A - B) / w, 0.); sq = (A - B) ** 2 - (A * (1 - A) + B * (1 - B)) / (N - 1); v = np.where(pick, e ** 2 - sq / w, 0.)
    return e, v, pick

def others(first, extra, cap, rng, panel=15):
    """green rule: how many runs each system gets on each task, decided by the first runs of the best `panel` OTHER systems only.
    extra = price in full runs, cap = most runs per task. returns runs m[s,t] and the forecast luck"""
    k, n = first.shape; m = np.ones((k, n), int); vh = np.zeros((k, n)); tot = first.sum(1)
    for j in range(k):
        oth = np.array([s for s in np.argsort(-tot, kind="stable") if s != j][:panel]); s = first[oth].sum(0); q = len(oth)
        vh[j] = (s + .5) * (q - s + .5) / ((q + 1) * (q + 2)); steps = np.arange(1, cap)
        gain = vh[j][:, None] / (steps * (steps + 1)); o = np.lexsort((rng.random(gain.size), -gain.ravel()))[:int(round(extra * n))]
        m[j] += np.bincount(o // (cap - 1), minlength=n)
    return m, vh

def even_left(c):                                            # luck left when c extra full runs are spread evenly (whole runs)
    k = int(np.floor(c + 1e-9)); return (1 - (c - k)) / (1 + k) + (c - k) / (2 + k)
def even_price(f):                                           # price at which even reruns leave the share f
    k = 1
    while 1 / (k + 1) > f: k += 1
    return (k - 1) + (1 / k - f) / (1 / k - 1 / (k + 1))
def chain(better, sc):                                       # number of places: longest chain of clearly different systems
    lev = {}
    for s in np.argsort(-sc, kind="stable"): lev[s] = 1 + max([lev[t] for t in lev if better[t, s]], default=0)
    return max(lev.values())
def strict(pairs, alpha=.05):                                # bell-curve limit for `pairs` two-sided comparisons at once
    lo, hi = 1., 6.
    for _ in range(60): mid = (lo + hi) / 2; lo, hi = (mid, hi) if 1 - erf(mid / sqrt(2)) > alpha / pairs else (lo, mid)
    return lo

def exam(name, R, top=10):
    Y, sy, P = load(name, R); k, n, R = Y.shape; order = np.argsort(-Y.mean(2).sum(1), kind="stable"); Y = Y[order]; sy = [sy[i] for i in order]
    I, J = np.triu_indices(k, 1); T = J < top; every = np.ones_like(T); S = Y.sum(1); o = {"list": name, "systems": k, "tasks": n, "runs": R, "solved by the first ten": Y[:top].mean()}
    vc = Y.var(2, ddof=1); V = vc.sum(1); V2 = V[I] + V[J]; rng = np.random.default_rng(0)
    W = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, 200)]).T                                # real list + 200 lists with redrawn tasks
    # A: does one run foretell how far the gap moves in the next?
    num, den, cov = np.zeros(len(I)), np.zeros(len(I)), np.zeros(len(I))
    for r in range(R):
        H = (Y[I, :, r] != Y[J, :, r]).sum(1)
        for s in range(R):
            if s != r: mv = S[I, r] - S[J, r] - S[I, s] + S[J, s]; num += mv ** 2; den += 2 * H; cov += np.abs(mv) <= Z95 * np.sqrt(2 * H) + 1e-9
    Hm = np.mean([(Y[I, :, r] != Y[J, :, r]).sum(1) for r in range(R)], 0); o["A luck's share of the paired spread, first ten | all"] = [V2[T].sum() / Hm[T].sum(), V2.sum() / Hm.sum()]
    o["A real moves between runs over the paired forecast, first ten | all"] = [num[T].sum() / den[T].sum(), num.sum() / den.sum()]
    ok = V > .5; o["A score moves between runs over independent luck (1 = tasks don't share luck), systems"] = [float((S[ok].var(1, ddof=1) / V[ok]).mean()), int(ok.sum())]
    o["A next gap inside the forecast 95% band, first ten | all"] = [cov[T].mean() / (R * (R - 1)), cov.mean() / (R * (R - 1))]
    # R: every failed task gets one more try, a pass counts
    gain = np.array([((1 - Y[:, :, r]) * Y[:, :, s]).mean(1) for r in range(R) for s in range(R) if r != s]).mean(0) * 100
    o["R second chance for failures adds points: mean of the first ten, least, most"] = [gain[:top].mean(), gain[:top].min(), gain[:top].max()]
    # Y and G: slopes (1 = right size of the gaps) and luck left
    for N in (2, 3) if R >= 5 else (2,):
        m = R - N; acc = {q: 0. for q in ("corrected", "plain average", "new runs only", "others choose")}; sq = 0.; ms = {q: 0. for q in acc}; own = price = 0.; zz = []
        for r0 in range(R):
            ix = [(r0 + i) % R for i in range(R)]; first = Y[:, :, ix[0]]; a = Y[:, :, ix[:N]].mean(2); e, v, pick = disputes(first, a, N, I, J); nw = Y[:, :, ix[1:N]].mean(2)
            mm, _ = others(first, .5 * (N - 1), N, rng); cs = np.cumsum(Y[:, :, ix], 2); g = np.take_along_axis(cs, mm[..., None] - 1, 2)[..., 0] / mm
            est = {"corrected": e, "plain average": np.where(pick, a[I] - a[J], 0.), "new runs only": np.where(pick, nw[I] - nw[J], 0.), "others choose": g[I] - g[J]}
            held = Y[:, :, ix[N:]]; hd = [(held[I, :, u] - held[J, :, u]) @ W for u in range(m)]; Dh = sum(hd) / m
            for q in est: acc[q] = acc[q] + ((est[q] @ W) * Dh).sum(0); ms[q] = ms[q] + (((est[q] @ W[:, :1])[:, 0] - Dh[:, 0]) ** 2 - V2 / m) / R
            sq = sq + sum((hd[u] * hd[z]).sum(0) for u in range(m) for z in range(m) if u != z) / (m * (m - 1)); own = own + v.sum(1) / R; price = price + pick.mean(1) * (N - 1) / R
            v0 = np.where(pick, 1 - e ** 2, 0.).sum(1); z = (np.where(pick, first[I] - first[J], 0.) - e).sum(1) / np.sqrt(np.maximum(v0, 1e-9)); zz.append(np.abs(z[v0 > 3]) > Z95)
        for q in acc: b = acc[q] / sq; o[f"slope, {N} runs, {q} (spread)"] = [b[0], b[1:].std()]
        o[f"Y {N} runs: price first ten | all"] = [price[T].mean(), price.mean()]
        o[f"Y {N} runs: luck left, own forecast, first ten | all"] = [own[T].sum() / V2[T].sum(), own.sum() / V2.sum()]
        o[f"Y {N} runs: luck left, measured on unseen runs, first ten | all"] = [ms["corrected"][T].sum() / V2[T].sum(), ms["corrected"].sum() / V2.sum()]
        o[f"Y {N} runs: even reruns would leave at that price, first ten"] = even_left(price[T].mean()); o[f"Y {N} runs: built-in drift alarm rings"] = np.concatenate(zz).mean()
    for c in (.5, 1.):
        act, fc = [], []
        for r0 in range(R):
            mm, vh = others(Y[:, :, r0], c, R, rng); act.append([(vc[:top] / mm[:top]).sum(), (vc / mm).sum()]); fc.append([(vh[:top] / mm[:top]).sum() / vh[:top].sum(), (vh / mm).sum() / vh.sum()])
        f = np.sum(act, 0) / R / [vc[:top].sum(), vc.sum()]; o[f"G +{c} runs: luck left, first ten | all"] = list(f); o[f"G +{c} runs: forecast from one run, first ten | all"] = list(np.mean(fc, 0))
        o[f"G +{c} runs: even reruns leave; and need for the same, first ten"] = [even_left(c), even_price(f[0])]
        mo = np.ones((k, n), int); st = np.arange(1, R)                                                    # the unreachable best: true luck known (toy only)
        if P is not None:
            vt = (P * (1 - P))[order]
            for j in range(k): ga = vt[j][:, None] / (st * (st + 1)); mo[j] += np.bincount(np.argsort(-ga.ravel(), kind="stable")[:int(round(c * n))] // (R - 1), minlength=n)
            o[f"   toy, +{c} runs: best possible, first ten"] = (vt[:top] / mo[:top]).sum() / vt[:top].sum(); mm, _ = others(Y[:, :, 0], c, R, rng); o[f"   toy, +{c} runs: others choose, exact, first ten"] = (vt[:top] / mm[:top]).sum() / vt[:top].sum()
    # P: places among the first ten
    t = min(top, k); ii, jj = np.triu_indices(t, 1); cs = strict(len(ii)); X = Y[:t]; G = {}
    def places(D, Vr, c):
        zz = np.where(Vr > 1e-9, D / np.sqrt(np.maximum(Vr, 1e-9)), np.sign(D) * 99); b = np.zeros((t, t), bool); b[ii, jj] = zz > c; b[jj, ii] = zz < -c
        sc = np.zeros(t); np.add.at(sc, ii, D); np.add.at(sc, jj, -D); return chain(b, sc)
    for cn, c in (("one by one", Z95), ("strict", cs)):
        for r in range(R):
            d = X[ii, :, r] - X[jj, :, r]; D = d.sum(1); H = (d ** 2).sum(1); G.setdefault(f"one run, same tasks, {cn}", []).append(places(D, H, c)); G.setdefault(f"one run, new tasks, {cn}", []).append(places(D, H - D ** 2 / n, c))
            a = X[:, :, [(r + i) % R for i in range(R)]].mean(2); e, v, pick = disputes(X[:, :, r], a, R, ii, jj, True)
            G.setdefault(f"disputes x{R}, same tasks, {cn}", []).append(places(e.sum(1), v.sum(1), c)); G.setdefault(f"disputes x{R}, new tasks, {cn}", []).append(places(e.sum(1), (e ** 2).sum(1) - e.sum(1) ** 2 / n, c))
        a = X.mean(2); d = a[ii] - a[jj]; D = d.sum(1); L = (V[:t][ii] + V[:t][jj]) / R
        G[f"all x{R}, same tasks, {cn}"] = [places(D, L, c)]; G[f"all x{R}, new tasks, {cn}"] = [places(D, (d ** 2).sum(1) - D ** 2 / n, c)]
        G[f"endless runs, new tasks, {cn}"] = [places(D, np.maximum((d ** 2).sum(1) - D ** 2 / n - L, 1e-6), c)]
    o["P share of tasks on which the first ten are split in one run"] = float(np.mean([(X[:, :, r].min(0) != X[:, :, r].max(0)).mean() for r in range(R)]))
    for q in G: o["P places, " + q] = float(np.mean(G[q]))
    # S: does the order of neighbors survive one more run?   L: the leader's lead over places 2 to 5
    fo, ac, wi, first1, lead = [], [], [], [], {"one run": [], "corrected": [], "unseen runs": []}
    for r in range(R):
        od = np.lexsort((np.random.default_rng(r).random(k), -S[:, r]))
        for u in range(k - 1):
            i, j = od[u], od[u + 1]; H = (Y[i, :, r] != Y[j, :, r]).sum(); D = S[i, r] - S[j, r]
            for s in range(R):
                if s != r and H: q = S[i, s] - S[j, s]; fo.append(.5 * (1 - erf(D / sqrt(2 * H) / sqrt(2)))); ac.append(.5 if q == 0 else float(q < 0)); wi.append(u < top - 1)
        for s in range(R):
            if s != r: first1.append((S[od[0], s] >= S[:, s].max()) / (S[:, s] == S[:, s].max()).sum())
        N = min(3, R - 1); ix = [(r + i) % R for i in range(R)]; five = od[:5]; a = Y[five][:, :, ix[:N]].mean(2); e, _, _ = disputes(Y[five][:, :, r], a, N, np.zeros(4, int), np.arange(1, 5), True)
        lead["one run"].append((S[five[0], r] - S[five[1:], r]).mean()); lead["corrected"].append(e.sum(1).mean()); h = Y[five][:, :, ix[N:]].mean(2).sum(1); lead["unseen runs"].append((h[0] - h[1:]).mean())
    fo, ac, wi = map(np.array, (fo, ac, wi)); o["S neighbors swap in the next run: forecast, actual (first ten)"] = [fo[wi].mean(), ac[wi].mean()]; o["S same, all"] = [fo.mean(), ac.mean()]
    o["S the first of one run is first again in the next"] = float(np.mean(first1)); o["L lead of the first over places 2 to 5 in tasks: one run, corrected x3, unseen runs"] = [float(np.mean(v)) for v in lead.values()]
    if P is not None:
        P = P[order]; vt = (P * (1 - P)).sum(1); o["   toy truth: luck's share, first ten"] = (vt[I] + vt[J])[T].sum() / ((vt[I] + vt[J])[T].sum() + ((P[I] - P[J]) ** 2).sum(1)[T].sum())
    return o

def say(o):
    for q, v in o.items(): print(f"   {q}: " + (", ".join(f"{u:.3f}" for u in v) if isinstance(v, list) else f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))

if __name__ == "__main__":
    keep = {}
    for nm in sys.argv[1:]: print(nm); keep[nm] = exam(nm, 4 if nm.startswith("arx") else 5); say(keep[nm]); sys.stdout.flush()
    if not any(nm.startswith("toy") for nm in keep): json.dump({a: {q: (list(map(float, v)) if isinstance(v, list) else v if isinstance(v, (str, int)) else float(v)) for q, v in b.items()} for a, b in keep.items()}, open(os.path.join(HERE, "exam_" + "_".join(keep).replace("+", "-") + ".json"), "w"), indent=1)

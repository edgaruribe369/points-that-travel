# Twins: systems with at least 10 runs on every task. First five runs against the next five: same name, is it the same thing?
# use: python twins.py NAME ...
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for nm in sys.argv[1:]:
    d = np.load(os.path.join(HERE, "data", nm + ".npz")); cell = {}
    for s, t, r, y in zip(d["sys"], d["task"], d["run"], d["y"]): cell.setdefault((s, t), []).append((float(r) if r.replace(".", "", 1).isdigit() else r, y))
    ta = sorted({t for _, t in cell}); z = []
    for s in sorted({s for s, _ in cell}):
        if all(len(cell.get((s, t), ())) >= 10 for t in ta):
            X = np.array([[y for _, y in sorted(cell[s, t])[:10]] for t in ta]); a, b = X[:, :5], X[:, 5:]
            v = (a.var(1, ddof=1) + b.var(1, ddof=1)).sum() / 5; z.append((a.mean(1).sum() - b.mean(1).sum()) / v ** .5)
    z = np.array(z); print(nm, "twins:", len(z), "| gaps in units of luck:", np.round(np.sort(z), 2), "| mean square", round(float((z ** 2).mean()), 2) if len(z) else None)

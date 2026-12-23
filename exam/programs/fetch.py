# Reads ONLY the result columns of public per-run results (range requests, no trajectories, no account) and stores
# one small table per list:  data/<name>.npz  with  sys, task (names), run lists.   Prints counts, never results.
# use: python3.11 -I fetch.py OUTDIR [name ...]        needs pyarrow, fsspec, aiohttp
import sys, json, os, urllib.request
import numpy as np, pyarrow.parquet as pq, fsspec
HF = "https://huggingface.co"; UA = {"User-Agent": "research-reader/1.0"}
def tree(repo):
    u = f"{HF}/api/datasets/{repo}/tree/main?recursive=true"
    return [x["path"] for x in json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60)) if x["path"].endswith(".parquet")]
def cols(repo, path, want):
    fs = fsspec.filesystem("http", headers=UA)
    with fs.open(f"{HF}/datasets/{repo}/resolve/main/" + urllib.request.quote(path), cache_type="none") as f:
        p = pq.ParquetFile(f, pre_buffer=True); have = [c for c in want if c in p.schema_arrow.names]; m = p.metadata
        need = sum(m.row_group(g).column(c).total_compressed_size for g in range(m.num_row_groups) for c in range(m.num_columns)
                   if m.row_group(g).column(c).path_in_schema in have)
        print(f"   {path}: {m.num_rows} rows, {m.num_row_groups} row groups, result columns {need / 1e6:.2f} MB", flush=True)
        return p.read(columns=have).to_pydict(), m.num_rows
# name: (data set, license, folder filter, system columns, task column, run-order column, result column)
SRC = {
 "tb20":  ("yoonholee/terminalbench-trajectories", "Apache-2.0", "data/", ["agent", "model"], "task_name", "started_at", "reward"),
 "swe_py":("nebius/SWE-rebench-leaderboard-trajectories", "CC BY 4.0", "data/python_spring2026/", ["agent_config_id"], "instance_id", "run_index", "resolved"),
 "swe_ml":("nebius/SWE-rebench-leaderboard-trajectories", "CC BY 4.0", "data/multilingual_2026_07/", ["agent_config_id"], "instance_id", "run_index", "resolved"),
}
for m in ("1225", "0126", "0226", "0326", "0426", "0526", "0626", "0826", "0926", "1026", "1126"):
    SRC["arx" + m] = (f"MathArena/arxivmath-{m}_outputs", "CC BY-SA 4.0", "data/", ["model_config"], "problem_idx", "idx_answer", "correct")
if __name__ == "__main__":
    out = sys.argv[1]; names = sys.argv[2:] or list(SRC)
    for nm in names:
        repo, lic, folder, sc, tc, rc, yc = SRC[nm]; S, T, R, Y = [], [], [], []
        for p in tree(repo):
            if not p.startswith(folder): continue
            d, n = cols(repo, p, sc + [tc, rc, yc])
            S += [" | ".join(str(d[c][i]) for c in sc) for i in range(n)]; T += [str(v) for v in d[tc]]
            R += [str(v) for v in d[rc]]; Y += [np.nan if v is None else float(v) for v in d[yc]]
        np.savez_compressed(os.path.join(out, nm + ".npz"), sys=np.array(S), task=np.array(T), run=np.array(R), y=np.array(Y), source=np.array([repo, lic]))
        cell = {}
        for s, t in zip(S, T): cell[s, t] = cell.get((s, t), 0) + 1
        k = sorted(cell.values()); hist = {v: k.count(v) for v in sorted(set(k))}
        print(f"{nm}: rows {len(S)}, systems {len(set(S))}, tasks {len(set(T))}, runs per cell {hist}, results that are neither 0 nor 1: {sum(v not in (0., 1.) for v in Y)}", flush=True)

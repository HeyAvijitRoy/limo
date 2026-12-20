"""RQ4(a) cost: per-photo analysis time and memory of each face backend, one process, idle machine.

For each backend, a fresh child process loads the models, warms up on 3 photos, then analyses
100 Gallagher photos (seeded sample) and 100 LFW photos at the shipped 1024 px size, one at a
time. Reported: wall and CPU time per photo (median, mean, p90) and the process's peak working
set. OpenCV is limited to one thread in all backends so they are compared on equal footing.

Usage: python research/ipma/rq4_cost.py
Writes results/ipma/rq4/cost_per_photo.csv and cost_summary.csv.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd

import common

CHILD = r"""
import json, sys, time, psutil
sys.path.insert(0, {here!r})
import extract_faces as ef
ef.init({backend!r}, 1024)
paths = json.loads(sys.stdin.read())
for p in paths[:3]:
    ef.analyse(p)
rows = []
for p in paths[3:]:
    _, _, boxes, _, wall, cpu = ef.analyse(p)
    rows.append({{"path": p, "faces": len(boxes), "wall_s": wall, "cpu_s": cpu}})
mem = psutil.Process().memory_info()
print(json.dumps({{"rows": rows, "peak_wset_mb": getattr(mem, "peak_wset", mem.rss) / 2**20}}))
"""


def sample(paths, n, seed):
    rng = np.random.default_rng(seed)
    return [str(paths[i]) for i in sorted(rng.choice(len(paths), size=n, replace=False))]


def main():
    out = common.RESULTS / "rq4"
    out.mkdir(parents=True, exist_ok=True)
    sets = {"gallagher": sample(common.gallagher_images(), 103, common.SEED),
            "lfw": sample(common.lfw_images(), 103, common.SEED)}
    rows, summary = [], []
    for backend in ("dlib_hog", "dlib_cnn", "sface"):
        for dataset, paths in sets.items():
            code = CHILD.format(here=str(common.REPO / "research" / "ipma"), backend=backend)
            proc = subprocess.run([sys.executable, "-c", code], input=json.dumps(paths), capture_output=True,
                                  text=True, cwd=str(common.REPO), env={"PYTHONWARNINGS": "ignore",
                                                                         **__import__("os").environ})
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            frame = pd.DataFrame(result["rows"]).assign(backend=backend, dataset=dataset)
            rows.append(frame)
            summary.append({"backend": backend, "dataset": dataset, "photos": len(frame),
                            "median_wall_ms": frame.wall_s.median() * 1000, "mean_wall_ms": frame.wall_s.mean() * 1000,
                            "p90_wall_ms": frame.wall_s.quantile(0.9) * 1000, "mean_cpu_ms": frame.cpu_s.mean() * 1000,
                            "peak_wset_mb": result["peak_wset_mb"], "faces": int(frame.faces.sum())})
            print(json.dumps(summary[-1]), flush=True)
    pd.concat(rows).to_csv(out / "cost_per_photo.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "cost_summary.csv", index=False)
    common.write_json(out / "cost_run.json", common.run_metadata())


if __name__ == "__main__":
    main()

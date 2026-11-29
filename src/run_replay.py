"""Replay every downloaded MBO day into out/{ES,NQ}_YYYYMMDD.npz.

usage: python run_replay.py <raw_dir>
raw_dir holds Databento GLBX.MDP3 mbo downloads, one folder per contract (e.g. raw/ESZ6/<job>/glbx-mdp3-*.mbo.dbn.zst).
"""
import glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "raw")
files = sorted(glob.glob(os.path.join(RAW, "*", "*", "glbx-mdp3-*.mbo.dbn.zst")))
jobs = []
for f in files:
    sym = "ES" if os.sep + "ES" in f else "NQ"
    day = os.path.basename(f).split("-")[2][:8]
    out = os.path.join(HERE, "out", f"{sym}_{day}.npz")
    ok = False
    if os.path.exists(out):
        try:
            import numpy as np
            ok = "s_bb" in np.load(out).files
        except Exception:
            ok = False
    if not ok:
        jobs.append((f, out))
# biggest first so the pool finishes evenly
jobs.sort(key=lambda j: -os.path.getsize(j[0]))


def run(j):
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "replay.py"), j[0], j[1]], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        # a large NQ day needs ~6 GB; with too many in parallel a worker can die without output (out of memory)
        return f"FAILED {os.path.basename(j[0])} rc={r.returncode} {r.stderr.strip()[-600:]}"
    return r.stdout.strip()


with ThreadPoolExecutor(max_workers=2) as ex:
    for msg in ex.map(run, jobs):
        print(msg, flush=True)

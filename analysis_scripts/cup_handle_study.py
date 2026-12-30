"""Cup-and-handle event study on the 10 stocks: old (leaky) vs fixed detector.
Usage: python cup_handle_study.py <old_patterns.py> <new_patterns.py> <processed_full_dir> <out.json>"""
import importlib.util, json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m; sp.loader.exec_module(m); return m

old, new = load(sys.argv[1], "old"), load(sys.argv[2], "new")
out = {}
for name, m in (("old_leaky", old), ("fixed", new)):
    per, ev_all, base_all = {}, [], []
    for f in sorted(glob.glob(str(Path(sys.argv[3]) / "*.parquet"))):
        tk = Path(f).stem
        px = pd.read_parquet(f)["px_close"].dropna()
        ev = m.detect_cup_and_handle(px)
        fwd = px.shift(-10) / px - 1
        e = fwd.reindex(ev).dropna()
        ev_all += list(e - fwd.mean()); base_all.append(fwd.mean())
        per[tk] = {"n": len(e), "excess_mean_10d": float((e - fwd.mean()).mean()) if len(e) else None}
    x = np.array(ev_all)
    t, p = stats.ttest_1samp(x, 0.0) if len(x) > 2 else (np.nan, np.nan)
    out[name] = {"n_events": int(len(x)), "mean_excess_10d": float(x.mean()), "t": float(t), "p": float(p),
                 "share_positive": float((x > 0).mean()), "per_stock": per}
Path(sys.argv[4]).write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {a: v[a] for a in ("n_events", "mean_excess_10d", "t", "p", "share_positive")})

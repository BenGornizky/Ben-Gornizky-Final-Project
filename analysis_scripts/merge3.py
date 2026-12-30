"""Merge per-seed OOS stores (results3/s1, s2, s3) into results3/oos_store.pkl."""
import pickle
import sys
from pathlib import Path

R = Path(sys.argv[1])
store = {}
for p in sorted(R.glob("s*/oos_store.pkl")):
    store.update(pickle.load(open(p, "rb")))
print("merged", len(store), "runs from", sorted({s for s, _ in store}))
with open(R / "oos_store.pkl", "wb") as f:
    pickle.dump(store, f)

"""Calibration and top-20% metrics for temporal validation (same fits/seed as models.py).
Usage: python3 -I temporal_extra.py <outdir>
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import models as M
warnings.filterwarnings('ignore')
out = sys.argv[1]
c = M.c; y = c.delayed.values; Xall = M.design(c); Xd = M.design_disease_only(c)
tr = (c.year <= 2018).values; te = ~tr
res = {}
for name, (m, grid, donly) in M.make_models().items():
    X = Xd if donly else Xall
    est, _ = M.fit(m, grid, X[tr], y[tr], M.SEED)
    p = est.predict_proba(X[te])[:, 1]
    res[name] = {k: float(v) for k, v in M.metrics(y[te], p).items()}
json.dump(res, open(f'{out}/temporal_extra.json', 'w'), indent=1)
print(json.dumps(res, indent=1))

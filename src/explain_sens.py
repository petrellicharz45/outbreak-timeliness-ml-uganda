"""SHAP explanations, stability, LR coefficients and sensitivity analyses.
Usage: python3 -I explain_sens.py <outdir> <best_model_name>
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from itertools import combinations
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor
import shap
import models as M
warnings.filterwarnings('ignore')

out, best = sys.argv[1], sys.argv[2]
c = M.c; y = c.delayed.values; X = M.design(c)
GROUPS = {'Disease group': [k for k in X.columns if k.startswith('Disease')],
          'Region': [k for k in X.columns if k.startswith('Region')],
          'Month of onset': ['Month (sine)', 'Month (cosine)'],
          'Year of onset': ['Year of onset'],
          'District outbreaks, previous 12 months': ['District outbreaks, previous 12 months']}

def shap_values(est, Xs):
    e = shap.TreeExplainer(est)
    sv = e.shap_values(Xs)
    if isinstance(sv, list): sv = sv[1]
    if sv.ndim == 3: sv = sv[:, :, 1]
    base = e.expected_value
    base = base[1] if np.ndim(base) else base
    return sv, base

def grouped(sv):
    return pd.DataFrame({g: sv[:, [X.columns.get_loc(k) for k in ks]].sum(1) for g, ks in GROUPS.items()})

m, grid, _ = M.make_models()[best]
est, bp = M.fit(m, grid, X, y, M.SEED)
sv, base = shap_values(est, X)
np.save(f'{out}/shap_values.npy', sv); X.to_csv(f'{out}/X_design.csv', index=False)
g = grouped(sv)
imp = g.abs().mean().sort_values(ascending=False)
imp_feat = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
p_full = est.predict_proba(X)[:, 1]
pd.DataFrame({'p': p_full, 'y': y}).to_csv(f'{out}/full_fit_preds.csv', index=False)

# stability across folds: 4 repeats x 5 folds
ranks = []
for rep in range(4):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=M.SEED + rep).split(X, y):
        e2, _ = M.fit(M.make_models()[best][0], grid, X.iloc[tr], y[tr], M.SEED + rep)
        s2, _ = shap_values(e2, X.iloc[te])
        ranks.append(grouped(s2).abs().mean())
rk = pd.DataFrame(ranks)
rhos = [spearmanr(rk.iloc[i], rk.iloc[j]).correlation for i, j in combinations(range(len(rk)), 2)]
top = rk.idxmax(axis=1).value_counts().to_dict()

# penalised LR standardised coefficients on full data
lr, lgrid, _ = M.make_models()['Penalised logistic regression']
lre, lbp = M.fit(lr, lgrid, X, y, M.SEED)
coefs = pd.Series(lre.named_steps['m'].coef_[0], index=X.columns)

# SHAP by disease group (mean predicted risk and observed)
by_dis = c.assign(p=p_full).groupby('disease_group').agg(n=('delayed', 'size'), obs=('delayed', 'mean'), pred=('p', 'mean'))
by_year = c.assign(p=p_full).groupby('year').agg(n=('delayed', 'size'), obs=('delayed', 'mean'))

res = dict(best=best, best_params=bp, base_value=float(base), grouped_importance=imp.to_dict(), feature_importance=imp_feat.to_dict(),
           stability_spearman_median=float(np.nanmedian(rhos)), stability_spearman_iqr=[float(np.nanquantile(rhos, .25)), float(np.nanquantile(rhos, .75))],
           top_group_counts=top, n_stability_models=len(rk), lr_C=lbp, lr_coefs=coefs.to_dict(),
           by_disease=by_dis.round(3).to_dict(orient='index'))
print(json.dumps(res, indent=1, default=float))

# ---------- sensitivity analyses (5 repeats x 5 folds, reference LR and best ML) ----------
def rep_cv(d, outcome, reps=5):
    yy = d[outcome].values; XX = M.design(d)
    rows = []
    for rep in range(reps):
        oof = {k: np.zeros(len(yy)) for k in ['Penalised logistic regression', best]}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=M.SEED + rep).split(XX, yy):
            for name in oof:
                mm, gg, _ = M.make_models()[name]
                e3, _ = M.fit(mm, gg, XX.iloc[tr], yy[tr], M.SEED + rep)
                oof[name][te] = e3.predict_proba(XX.iloc[te])[:, 1]
        for name, p in oof.items():
            mt = M.metrics(yy, p); rows.append(dict(model=name, auroc=mt['auroc'], auprc=mt['auprc']))
    r = pd.DataFrame(rows).groupby('model').median()
    return dict(n=len(d), events=int(yy.sum()), **{f'{k}_{mname}': float(r.loc[mname, k]) for mname in r.index for k in ['auroc', 'auprc']})

sens = {}
sens['Excluding 0-day intervals'] = rep_cv(c[c.days > 0].reset_index(drop=True), 'delayed')
sens['Outbreaks starting 2015-2020 only'] = rep_cv(c[c.year >= 2015].reset_index(drop=True), 'delayed')
sens['Delayed detection defined as >14 days'] = rep_cv(c, 'delayed14')
# continuous outcome
yl = np.log1p(c.days.values); r2 = {'Ridge regression': [], 'XGBoost regressor': []}; mae = {k: [] for k in r2}
for rep in range(5):
    for tr, te in KFold(5, shuffle=True, random_state=M.SEED + rep).split(X):
        for name, (mm, gg) in {'Ridge regression': (Ridge(), {'alpha': [0.1, 1, 10, 100]}),
                               'XGBoost regressor': (XGBRegressor(n_estimators=200, subsample=0.8, random_state=M.SEED, n_jobs=1, verbosity=0),
                                                     {'max_depth': [2, 3], 'learning_rate': [0.03, 0.1]})}.items():
            gs = GridSearchCV(mm, gg, cv=3, scoring='neg_mean_squared_error').fit(X.iloc[tr], yl[tr])
            pr = gs.predict(X.iloc[te]); r2[name].append(r2_score(yl[te], pr)); mae[name].append(mean_absolute_error(np.expm1(yl[te]), np.expm1(pr)))
sens['Continuous outcome (log days)'] = {k: dict(r2_median=float(np.median(v)), mae_days_median=float(np.median(mae[k]))) for k, v in r2.items()}
print(json.dumps(sens, indent=1))
res['sensitivity'] = sens
json.dump(res, open(f'{out}/explain_sens.json', 'w'), indent=1, default=float)

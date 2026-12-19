"""Model development, internal (repeated CV) and temporal validation.
Usage: python3 -I models.py <outdir>
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
import statsmodels.api as sm
warnings.filterwarnings('ignore')

out = sys.argv[1]
SEED = 2026
c = pd.read_csv(f'{out}/cohort.csv')
c['month'] = c['month'].fillna(c['month'].mode().iloc[0])

def design(d):
    X = pd.DataFrame(index=d.index)
    for g in ['Rubella', 'VHF', 'Other']:            # reference: Measles
        X[f'Disease: {g}'] = (d.disease_group == g).astype(float)
    for r in ['Eastern', 'Northern', 'Western']:      # reference: Central
        X[f'Region: {r}'] = (d.region == r).astype(float)
    X['Year of onset'] = d.year.astype(float)
    X['Month (sine)'] = np.sin(2 * np.pi * d.month / 12)
    X['Month (cosine)'] = np.cos(2 * np.pi * d.month / 12)
    X['District outbreaks, previous 12 months'] = d.district_hist.astype(float)
    return X

def design_disease_only(d):
    return design(d)[['Disease: Rubella', 'Disease: VHF', 'Disease: Other']]

def make_models():
    lr = Pipeline([('sc', StandardScaler()), ('m', LogisticRegression(penalty='l2', solver='lbfgs', max_iter=5000))])
    return {
        'Disease group only': (Pipeline([('m', LogisticRegression(C=1e6, max_iter=5000))]), {}, True),
        'Penalised logistic regression': (lr, {'m__C': [0.01, 0.03, 0.1, 0.3, 1, 3]}, False),
        'Random forest': (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
                          {'max_depth': [3, 5, None], 'min_samples_leaf': [5, 15], 'max_features': ['sqrt', 0.6]}, False),
        'XGBoost': (XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
                                  random_state=SEED, n_jobs=1, verbosity=0),
                    {'max_depth': [2, 3], 'learning_rate': [0.03, 0.1], 'min_child_weight': [1, 5]}, False),
    }

def fit(model, grid, X, y, seed):
    if not grid:
        return model.fit(X, y), {}
    gs = GridSearchCV(model, grid, scoring='average_precision',
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=2, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_

def cal(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return inter, slope

def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    thr = np.quantile(p, 0.80)
    flag = p >= thr
    tp = (flag & (y == 1)).sum(); fp = (flag & (y == 0)).sum()
    fn = (~flag & (y == 1)).sum(); tn = (~flag & (y == 0)).sum()
    ci, cs = cal(y, p)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                cal_intercept=ci, cal_slope=cs, sens=tp / (tp + fn), spec=tn / (tn + fp),
                ppv=tp / (tp + fp) if tp + fp else np.nan, flagged=int(flag.sum()))

if __name__ == '__main__':
    y = c.delayed.values
    Xall = design(c); Xd = design_disease_only(c)
    REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    rows, oof_store, params_store = [], {}, {}
    for rep in range(REPEATS):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        oof = {k: np.zeros(len(y)) for k in make_models()}
        for tr, te in skf.split(Xall, y):
            for name, (m, grid, donly) in make_models().items():
                X = Xd if donly else Xall
                est, bp = fit(m, grid, X.iloc[tr], y[tr], SEED + rep)
                oof[name][te] = est.predict_proba(X.iloc[te])[:, 1]
                params_store.setdefault(name, []).append(bp)
        for name, p in oof.items():
            rows.append(dict(model=name, repeat=rep, **metrics(y, p)))
        oof_store[rep] = oof
        print('repeat', rep, 'done', flush=True)
    res = pd.DataFrame(rows); res.to_csv(f'{out}/cv_metrics_by_repeat.csv', index=False)
    pd.DataFrame({f'{k}': v for k, v in oof_store[0].items()}).assign(y=y).to_csv(f'{out}/oof_repeat0.csv', index=False)
    # pooled oof across repeats for calibration plot
    pooled = pd.concat([pd.DataFrame(v).assign(y=y) for v in oof_store.values()])
    pooled.to_csv(f'{out}/oof_all_repeats.csv', index=False)
    summ = res.drop(columns='repeat').groupby('model').agg(['median', lambda s: s.quantile(.025), lambda s: s.quantile(.975)])
    summ.to_csv(f'{out}/cv_summary.csv'); print(summ.round(3).to_string())
    # paired differences in AUROC / AUPRC vs penalised LR
    piv = res.pivot(index='repeat', columns='model', values='auroc'); piv2 = res.pivot(index='repeat', columns='model', values='auprc')
    diffs = {}
    for k in piv.columns:
        d = piv[k] - piv['Penalised logistic regression']; d2 = piv2[k] - piv2['Penalised logistic regression']
        diffs[k] = dict(auroc_diff_median=d.median(), auroc_lo=d.quantile(.025), auroc_hi=d.quantile(.975), auroc_prop_better=(d > 0).mean(),
                        auprc_diff_median=d2.median(), auprc_lo=d2.quantile(.025), auprc_hi=d2.quantile(.975))
    json.dump(diffs, open(f'{out}/cv_diffs.json', 'w'), indent=1); print(json.dumps(diffs, indent=1))
    # most frequent tuned hyperparameters
    hp = {k: pd.Series([json.dumps(x, sort_keys=True) for x in v]).value_counts().head(3).to_dict() for k, v in params_store.items()}
    json.dump(hp, open(f'{out}/hyperparams.json', 'w'), indent=1)

    # ---- temporal validation ----
    tr = (c.year <= 2018).values; te = ~tr
    temporal = {'n_train': int(tr.sum()), 'events_train': int(y[tr].sum()), 'n_test': int(te.sum()), 'events_test': int(y[te].sum())}
    rng = np.random.default_rng(SEED)
    tpreds = {}
    for name, (m, grid, donly) in make_models().items():
        X = Xd if donly else Xall
        est, bp = fit(m, grid, X[tr], y[tr], SEED)
        p = est.predict_proba(X[te])[:, 1]; tpreds[name] = p
        yt = y[te]; boots = []
        for _ in range(2000):
            i = rng.integers(0, len(yt), len(yt))
            if yt[i].sum() in (0, len(i)): continue
            boots.append((roc_auc_score(yt[i], p[i]), average_precision_score(yt[i], p[i])))
        b = np.array(boots)
        temporal[name] = dict(auroc=roc_auc_score(yt, p), auroc_lo=np.quantile(b[:, 0], .025), auroc_hi=np.quantile(b[:, 0], .975),
                              auprc=average_precision_score(yt, p), auprc_lo=np.quantile(b[:, 1], .025), auprc_hi=np.quantile(b[:, 1], .975),
                              brier=brier_score_loss(yt, p), mean_pred=float(p.mean()), obs=float(yt.mean()))
    json.dump(temporal, open(f'{out}/temporal.json', 'w'), indent=1, default=float); print(json.dumps(temporal, indent=1, default=float))

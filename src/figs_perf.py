"""Figure 3: ROC, precision-recall and calibration of the four models (out-of-fold predictions).
Usage: python3 -I figs_perf.py <outdir>
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
o0 = pd.read_csv(f'{out}/oof_repeat0.csv'); pooled = pd.read_csv(f'{out}/oof_all_repeats.csv')
summ = pd.read_csv(f'{out}/cv_metrics_by_repeat.csv').groupby('model')[['auroc', 'auprc']].median()
models = ['Disease group only', 'Penalised logistic regression', 'Random forest', 'XGBoost']
cols = ['#9AA5B1', '#4A6FA5', '#2E8B57', '#C0763A']
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5))
y = o0.y.values; prev = y.mean()
for m, col in zip(models, cols):
    f, t, _ = roc_curve(y, o0[m]); axs[0].plot(f, t, color=col, lw=1.4, label=f'{m} ({summ.loc[m, "auroc"]:.2f})')
    pr, rc, _ = precision_recall_curve(y, o0[m]); axs[1].plot(rc, pr, color=col, lw=1.4, label=f'{m} ({summ.loc[m, "auprc"]:.2f})')
    d = pooled[[m, 'y']].copy(); d['bin'] = pd.qcut(d[m].rank(method='first'), 10, labels=False)
    b = d.groupby('bin').agg(p=(m, 'mean'), o=('y', 'mean'))
    axs[2].plot(b.p, b.o, 'o-', color=col, ms=3.5, lw=1.1, label=m)
axs[0].plot([0, 1], [0, 1], ls=':', color='grey'); axs[0].set_xlabel('1 − specificity'); axs[0].set_ylabel('Sensitivity')
axs[0].set_title('a  ROC curves (median AUROC)', loc='left', fontweight='bold', fontsize=9)
axs[1].axhline(prev, ls=':', color='grey'); axs[1].text(0.45, prev - 0.05, f'Prevalence {prev:.2f}', ha='center', fontsize=7, color='grey')
axs[1].set_xlabel('Recall (sensitivity)'); axs[1].set_ylabel('Precision (PPV)')
axs[1].set_title('b  Precision–recall (median AUPRC)', loc='left', fontweight='bold', fontsize=9)
axs[2].plot([0, 0.6], [0, 0.6], ls=':', color='grey'); axs[2].set_xlim(0, 0.6); axs[2].set_ylim(0, 0.6)
axs[2].set_xlabel('Mean predicted risk (decile)'); axs[2].set_ylabel('Observed proportion delayed')
axs[2].set_title('c  Calibration', loc='left', fontweight='bold', fontsize=9)
for a in axs: a.spines[['top', 'right']].set_visible(False)
for a in axs[:2]: a.legend(frameon=False, fontsize=6.8, loc='lower right' if a is axs[0] else 'upper right')
fig.tight_layout(); fig.savefig(f'{out}/Fig3_performance.png', dpi=300); plt.close(fig)
print('ok')

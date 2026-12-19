"""Figures 4-5: SHAP summary, dependence and local explanation.
Usage: python3 -I figs_shap.py <outdir>
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
sv = np.load(f'{out}/shap_values.npy'); X = pd.read_csv(f'{out}/X_design.csv')
c = pd.read_csv(f'{out}/cohort.csv'); res = json.load(open(f'{out}/explain_sens.json'))
pr = pd.read_csv(f'{out}/full_fit_preds.csv')
G = {'Disease group': [k for k in X.columns if k.startswith('Disease')], 'Region': [k for k in X.columns if k.startswith('Region')],
     'Month of onset': ['Month (sine)', 'Month (cosine)'], 'Year of onset': ['Year of onset'],
     'District outbreaks, previous 12 months': ['District outbreaks, previous 12 months']}
gs = pd.DataFrame({g: sv[:, [X.columns.get_loc(k) for k in ks]].sum(1) for g, ks in G.items()})
imp = gs.abs().mean().sort_values()

# ---- Figure 4 ----
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={'width_ratios': [1, 1.35]})
axs[0].barh(imp.index, imp.values, color='#2E8B57')
for i, v in enumerate(imp.values): axs[0].text(v + 0.0005, i, f'{v:.3f}', va='center', fontsize=7.5)
axs[0].set_xlabel('Mean |SHAP value| (predicted risk)'); axs[0].set_title('a  Global importance (grouped predictors)', loc='left', fontweight='bold', fontsize=9)
axs[0].spines[['top', 'right']].set_visible(False); axs[0].set_xlim(0, imp.max() * 1.25)
fi = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values()
rng = np.random.default_rng(0); ax = axs[1]
for i, f in enumerate(fi.index):
    v = X[f].values; vn = (v - v.min()) / (v.max() - v.min() + 1e-9)
    ax.scatter(sv[:, X.columns.get_loc(f)], i + rng.uniform(-0.3, 0.3, len(v)), c=vn, cmap='coolwarm', s=6, alpha=0.75, lw=0)
ax.axvline(0, color='black', lw=0.7); ax.set_yticks(range(len(fi))); ax.set_yticklabels(fi.index, fontsize=7.5)
ax.set_xlabel('SHAP value (change in predicted risk)'); ax.set_title('b  SHAP summary (individual predictors)', loc='left', fontweight='bold', fontsize=9)
sm = plt.cm.ScalarMappable(cmap='coolwarm'); cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01); cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High']); cb.set_label('Predictor value', fontsize=7.5)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{out}/Fig4_shap_summary.png', dpi=300); plt.close(fig)

# ---- Figure 5 ----
fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.6)); axs = axs.ravel()
order = ['Measles', 'Rubella', 'VHF', 'Other']
axs[0].boxplot([gs.loc[c.disease_group == g, 'Disease group'] for g in order], tick_labels=order, widths=0.5, flierprops=dict(ms=2))
axs[0].axhline(0, color='grey', lw=0.6); axs[0].set_ylabel('SHAP value'); axs[0].set_title('a  Disease group', loc='left', fontweight='bold', fontsize=9)
axs[1].scatter(c.year + rng.uniform(-0.2, 0.2, len(c)), gs['Year of onset'], s=6, alpha=0.5, color='#4A6FA5', lw=0)
axs[1].axhline(0, color='grey', lw=0.6); axs[1].set_xticks([2000, 2005, 2010, 2015, 2020]); axs[1].set_xlabel('Year of onset'); axs[1].set_title('b  Year of onset', loc='left', fontweight='bold', fontsize=9)
axs[2].scatter(c.month.fillna(c.month.mode()[0]) + rng.uniform(-0.25, 0.25, len(c)), gs['Month of onset'], s=6, alpha=0.5, color='#4A6FA5', lw=0)
axs[2].axhline(0, color='grey', lw=0.6); axs[2].set_xticks(range(1, 13)); axs[2].set_xticklabels('JFMAMJJASOND'); axs[2].set_xlabel('Month of onset')
axs[2].set_title('c  Month of onset', loc='left', fontweight='bold', fontsize=9)
# local explanation: delayed outbreak with highest predicted risk
i = int(pr.p.where(c.delayed == 1).idxmax())
loc = gs.iloc[i].sort_values(key=np.abs)
axs[3].barh(range(len(loc)), loc.values, color=np.where(loc.values > 0, '#B23A48', '#4A6FA5'))
axs[3].set_yticks(range(len(loc))); axs[3].set_yticklabels([s.replace(', previous 12 months', '') for s in loc.index], fontsize=7)
axs[3].axvline(0, color='black', lw=0.6)
r = c.iloc[i]
axs[3].set_title('d  Local explanation', loc='left', fontweight='bold', fontsize=9)
axs[3].set_xlabel(f'SHAP value\n{r.EMERGENCYNAME}, {r.region}, {int(r.year)}: base {res["base_value"]:.2f} → predicted {pr.p[i]:.2f}', fontsize=7.5)
for a in axs: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{out}/Fig5_shap_dependence.png', dpi=300); plt.close(fig)
json.dump(dict(local_index=i, disease=r.EMERGENCYNAME, district=r.DISTRICT, region=r.region, year=int(r.year), days=int(r.days),
               pred=float(pr.p[i]), contrib=gs.iloc[i].to_dict(),
               shap_by_group_disease=gs.groupby(c.disease_group)['Disease group'].mean().to_dict(),
               shap_year_by_year=gs.groupby(c.year)['Year of onset'].mean().to_dict()),
          open(f'{out}/shap_figs.json', 'w'), indent=1, default=float)
print('ok')

"""Table 1, Figure 1 (flow) and Figure 2 (detection intervals).
Usage: python3 -I describe.py <outdir>
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, chi2_contingency, mannwhitneyu
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1]
c = pd.read_csv(f'{out}/cohort.csv'); flow = json.load(open(f'{out}/flow.json'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})

# ---------------- Table 1 ----------------
rows = []
def cat(var, label, order):
    tab = pd.crosstab(c[var], c.delayed).reindex(order)
    p = chi2_contingency(tab.values)[1]
    exp = chi2_contingency(tab.values)[3]
    test = 'chi2'
    if (exp < 5).any():
        # Fisher-Freeman-Halton approximated by Monte-Carlo permutation
        rng = np.random.default_rng(1); obs = chi2_contingency(tab.values)[0]; cnt = 0
        for _ in range(5000):
            yy = rng.permutation(c.delayed.values)
            t2 = pd.crosstab(c[var], yy).reindex(order).values
            cnt += chi2_contingency(t2)[0] >= obs
        p = (cnt + 1) / 5001; test = 'permutation'
    rows.append([label, '', '', '', f'{p:.3f}' if p >= 0.001 else '<0.001', test])
    for lev in order:
        t, d = tab.loc[lev, 0], tab.loc[lev, 1]; n = t + d
        rows.append([f'   {lev}', f'{t} ({t / (c.delayed == 0).sum() * 100:.1f})', f'{d} ({d / (c.delayed == 1).sum() * 100:.1f})',
                     f'{n} ({d / n * 100:.1f})', '', ''])
def cont(var, label):
    a, b = c.loc[c.delayed == 0, var], c.loc[c.delayed == 1, var]
    p = mannwhitneyu(a, b).pvalue
    f = lambda s: f'{s.median():.0f} ({s.quantile(.25):.0f}–{s.quantile(.75):.0f})'
    rows.append([label, f(a), f(b), f(c[var]), f'{p:.3f}' if p >= 0.001 else '<0.001', 'Mann-Whitney'])

c['period'] = pd.cut(c.year, [0, 2014, 2016, 2018, 2020], labels=['2000–2014', '2015–2016', '2017–2018', '2019–2020'])
cat('disease_group', 'Disease group', ['Measles', 'Rubella', 'VHF', 'Other'])
cat('region', 'Region', ['Central', 'Eastern', 'Northern', 'Western'])
cat('period', 'Year of onset', ['2000–2014', '2015–2016', '2017–2018', '2019–2020'])
cont('district_hist', 'District outbreaks in previous 12 months, median (IQR)')
cont('days', 'Start to detection, days, median (IQR)')
t1 = pd.DataFrame(rows, columns=['Characteristic', 'Timely', 'Delayed', 'Total', 'p', 'test'])
t1.to_csv(f'{out}/table1.csv', index=False); print(t1.to_string())

desc = dict(n=len(c), delayed=int(c.delayed.sum()), pct=float(c.delayed.mean() * 100),
            median=float(c.days.median()), q1=float(c.days.quantile(.25)), q3=float(c.days.quantile(.75)),
            zero=int((c.days == 0).sum()), within1=int((c.days <= 1).sum()), max=int(c.days.max()),
            delayed14=int(c.delayed14.sum()),
            years=[int(c.year.min()), int(c.year.max())], n_2015_2020=int((c.year >= 2015).sum()),
            districts=int(c.DISTRICT.nunique()),
            by_disease=c.groupby('EMERGENCYNAME').agg(n=('delayed', 'size'), delayed=('delayed', 'sum'), median=('days', 'median')).to_dict(orient='index'),
            by_group=c.groupby('disease_group').agg(n=('delayed', 'size'), delayed=('delayed', 'sum'), median=('days', 'median'),
                                                    q1=('days', lambda s: s.quantile(.25)), q3=('days', lambda s: s.quantile(.75))).to_dict(orient='index'),
            by_year=c.groupby('year').agg(n=('delayed', 'size'), delayed=('delayed', 'sum')).to_dict(orient='index'))
json.dump(desc, open(f'{out}/describe.json', 'w'), indent=1, default=float)

# ---------------- Figure 1: flow ----------------
fig, ax = plt.subplots(figsize=(7, 6.2)); ax.axis('off'); ax.set_xlim(0, 10.4); ax.set_ylim(1.2, 9.8)
def box(x, y, w, h, t, fc='#EEF2F7'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02', fc=fc, ec='#33415C', lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=8.5)
box(0.3, 8.6, 4.9, 1.0, f'Outbreak records in the compendium,\n2000–2020 (n = {flow["total"]})')
excl = (f'Excluded (n = {flow["total"] - flow["analysed"]}):\n'
        f'• COVID-19 (n = {flow["excl_covid"]})\n• Malaria (n = {flow["excl_malaria"]})\n'
        f'• Non-infectious events (n = {flow["excl_noninfectious"]})\n'
        f'• No start-to-detection interval (n = {flow["excl_no_interval"]})\n'
        f'• Implausible interval >365 days (n = {flow["excl_implausible"]})')
ax.add_patch(FancyBboxPatch((5.3, 5.8), 4.9, 2.4, boxstyle='round,pad=0.02', fc='#FFFFFF', ec='#33415C', lw=0.9))
ax.text(5.45, 7.0, excl, ha='left', va='center', fontsize=7.8)
box(0.3, 4.4, 4.9, 1.0, f'Outbreaks analysed\n(n = {flow["analysed"]})')
box(0.25, 1.6, 2.4, 1.2, f'Timely detection\n(≤7 days)\nn = {flow["analysed"] - flow["delayed"]}', fc='#E8F3EC')
box(2.85, 1.6, 2.4, 1.2, f'Delayed detection\n(>7 days)\nn = {flow["delayed"]}', fc='#FBEAEA')
ax.annotate('', (2.7, 5.4), (2.7, 8.6), arrowprops=dict(arrowstyle='->', color='#33415C'))
ax.plot([2.7, 5.3], [7.0, 7.0], color='#33415C', lw=0.9)
ax.annotate('', (1.3, 2.8), (2.2, 4.4), arrowprops=dict(arrowstyle='->', color='#33415C'))
ax.annotate('', (4.2, 2.8), (3.2, 4.4), arrowprops=dict(arrowstyle='->', color='#33415C'))
fig.savefig(f'{out}/Fig1_flow.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# ---------------- Figure 2: intervals by disease group and year ----------------
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={'width_ratios': [1.1, 1]})
order = ['Measles', 'Rubella', 'VHF', 'Other']
ax = axs[0]; rng = np.random.default_rng(3)
for i, g in enumerate(order):
    v = c.loc[c.disease_group == g, 'days'].values
    ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), np.log1p(v), s=9, alpha=0.45,
               c=np.where(v > 7, '#B23A48', '#4A6FA5'), lw=0)
    ax.hlines(np.log1p(np.median(v)), i - 0.3, i + 0.3, color='black', lw=1.6)
ax.axhline(np.log1p(7), ls='--', color='grey', lw=0.9); ax.text(3.45, np.log1p(7) + 0.08, '7 days', fontsize=7.5, color='grey', ha='right')
ticks = [0, 1, 3, 7, 14, 30, 60, 120]; ax.set_yticks(np.log1p(ticks)); ax.set_yticklabels(ticks)
ax.set_xticks(range(4)); ax.set_xticklabels([f'{g}\n(n = {(c.disease_group == g).sum()})' for g in order])
ax.set_ylabel('Days from start to detection'); ax.set_title('a  Interval by disease group', loc='left', fontsize=9.5, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)
ax = axs[1]
yr = c[c.year >= 2015].groupby('year').delayed.agg(['size', 'sum'])
ax.bar(yr.index, yr['size'] - yr['sum'], color='#4A6FA5', label='Timely (≤7 days)')
ax.bar(yr.index, yr['sum'], bottom=yr['size'] - yr['sum'], color='#B23A48', label='Delayed (>7 days)')
for x, (n, d) in yr.iterrows(): ax.text(x, n + 2, f'{d / n * 100:.0f}%', ha='center', fontsize=7.5)
ax.set_ylabel('Outbreaks'); ax.set_title('b  Outbreaks by year of onset, 2015–2020', loc='left', fontsize=9.5, fontweight='bold')
ax.legend(frameon=False, fontsize=7.5, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{out}/Fig2_intervals.png', dpi=300); plt.close(fig)
print(json.dumps({k: v for k, v in desc.items() if k not in ('by_disease', 'by_year')}, indent=1, default=float))

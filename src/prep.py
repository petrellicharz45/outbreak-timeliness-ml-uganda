"""Data preparation: cohort selection, outcome, predictors.
Usage: python3 -I prep.py <xlsx> <outdir>
"""
import sys, json
import numpy as np, pandas as pd

xlsx, out = sys.argv[1], sys.argv[2]
raw = pd.read_excel(xlsx, sheet_name='CleanedWorksheet2000_2020')
flow = {'total': len(raw)}

df = raw.copy()
df['EMERGENCYNAME'] = df['EMERGENCYNAME'].str.strip()
df['start'] = pd.to_datetime(df['STARTDATE'], errors='coerce')
df['detect'] = pd.to_datetime(df['DETECTDATE'], errors='coerce')

# harmonise region; impute from district (modal region of that district)
df['region'] = df['REGION'].astype('string').str.strip().str.title().replace({'Nothern': 'Northern'})
dmode = df.dropna(subset=['region']).groupby('DISTRICT')['region'].agg(lambda s: s.mode().iloc[0])
miss_region = df['region'].isna()
df.loc[miss_region, 'region'] = df.loc[miss_region, 'DISTRICT'].map(dmode)
flow['region_imputed_all'] = int(miss_region.sum())

# reference date for district history: start date, else detect date
df['refdate'] = df['start'].fillna(df['detect'])

# district outbreak history: outbreaks (any disease, full compendium) in same district in preceding 365 days
def history(row):
    if pd.isna(row.refdate):
        return np.nan
    same = df[(df.DISTRICT == row.DISTRICT) & df.refdate.notna()]
    return int(((same.refdate < row.refdate) & (same.refdate >= row.refdate - pd.Timedelta(days=365))).sum())
df['district_hist'] = df.apply(history, axis=1)

# ---- cohort ----
c = df.copy()
ex_covid_mal = c.EMERGENCYNAME.isin(['COVID-19', 'Malaria', 'Malaria outbreak'])
flow['excl_covid'] = int((c.EMERGENCYNAME == 'COVID-19').sum())
flow['excl_malaria'] = int(c.EMERGENCYNAME.isin(['Malaria', 'Malaria outbreak']).sum())
c = c[~ex_covid_mal]
noninf = (c['POISONING'] == 1) | (c.EMERGENCYNAME == 'Podoconiosis')
flow['excl_noninfectious'] = int(noninf.sum())
c = c[~noninf]
nointerval = c['StartDetect'].isna()
flow['excl_no_interval'] = int(nointerval.sum())
c = c[~nointerval]
implaus = (c['StartDetect'] < 0) | (c['StartDetect'] > 365)
flow['excl_implausible'] = int(implaus.sum())
c = c[~implaus]
dup = c.drop(columns=['SN']).duplicated()
flow['excl_duplicates'] = int(dup.sum())
c = c[~dup].copy()
flow['analysed'] = len(c)

# outcome
c['days'] = c['StartDetect'].astype(int)
c['delayed'] = (c['days'] > 7).astype(int)
c['delayed14'] = (c['days'] > 14).astype(int)
flow['delayed'] = int(c.delayed.sum())

# disease group
VHF = {'Ebola', 'Marburg', 'CCHF', 'Rift Valley Fever', 'Yellow Fever'}
def group(name):
    if name == 'Measles': return 'Measles'
    if name == 'Rubella': return 'Rubella'
    if name in VHF: return 'VHF'
    return 'Other'
c['disease_group'] = c.EMERGENCYNAME.map(group)

# month of onset (start date, else detect date minus interval)
onset = c['start'].fillna(c['detect'] - pd.to_timedelta(c['days'], unit='D'))
c['month'] = onset.dt.month
flow['month_missing'] = int(c['month'].isna().sum())
c['year'] = c['YEAR'].astype(int)
flow['district_hist_missing'] = int(c['district_hist'].isna().sum())
c['district_hist'] = c['district_hist'].fillna(0)

keep = ['SN', 'EMERGENCYNAME', 'DISEASECLASSIFICATION', 'disease_group', 'region', 'DISTRICT', 'year', 'month',
        'district_hist', 'days', 'delayed', 'delayed14']
c[keep].to_csv(f'{out}/cohort.csv', index=False)
json.dump(flow, open(f'{out}/flow.json', 'w'), indent=1)
print(json.dumps(flow, indent=1))
print(c.disease_group.value_counts().to_string())
print(c.groupby('disease_group').EMERGENCYNAME.unique().to_string())
print('month missing', c.month.isna().sum(), 'region missing', c.region.isna().sum())

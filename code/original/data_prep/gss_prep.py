
import pandas as pd, numpy as np, json
rng = np.random.default_rng(20261018)
import os
D = os.environ.get('GSS_DIR', '.')
df = pd.read_pickle(D+'/gss_sub.pkl')
YEARS=[2016,2018,2021,2022,2024]
ITEMS={'cappun':[1,2],'letin1a':[1,2,3,4,5],'natchld':[1,2,3],'premarsx':[1,2,3,4],'teensex':[1,2,3,4],'fefam':[1,2,3,4],
       'fepresch':[1,2,3,4],'spanking':[1,2,3,4],'affrmact':[1,2,3,4],'wrkwayup':[1,2,3,4,5],'sexeduc':[1,2],'happy':[1,2,3]}
df = df[df.year.isin(YEARS)].copy()
ok = np.ones(len(df), bool)
for v, cats in ITEMS.items(): ok &= df[v].isin(cats).values
cc = df[ok].copy()
print('complete cases', len(cc), cc.year.value_counts().sort_index().to_dict())
cc['w'] = cc.wtssps / cc.groupby('year').wtssps.transform('mean')
G = {
 'republicans': (cc.partyid.isin([5,6]), 'a Republican'),
 'democrats': (cc.partyid.isin([0,1]), 'a Democrat'),
 'white_evangelicals': ((cc.race==1)&(cc.relig==1)&(cc.reborn==1), 'a white evangelical (born-again) Protestant'),
 'religious_nones': (cc.relig==4, 'a person with no religious affiliation'),
 'black_americans': (cc.race==2, 'a Black American'),
 'women': (cc.sex==2, 'a woman'),
 'age65plus': (cc.age>=65, 'aged 65 or older'),
 'age18to29': (cc.age<=29, 'aged 18 to 29'),
}
def wdist(sub, v):
    cats = ITEMS[v]; w = sub.w.values; x = sub[v].values
    return [float(w[x==c].sum()/w.sum()) for c in cats]
out = {'items': ITEMS, 'years': YEARS, 'n_complete': int(len(cc)), 'n_by_year': {int(k):int(v) for k,v in cc.year.value_counts().sort_index().items()}, 'groups': {}}
prof_rows = []
for g, (mask, desc) in G.items():
    mask = mask.fillna(False).values.astype(bool)
    sub, comp = cc[mask], cc[~mask]
    rec = {'desc': desc, 'n': int(len(sub)), 'n_eff': float(sub.w.sum()**2/(sub.w**2).sum()), 'n_comp': int(len(comp)),
           'share_weighted': float(sub.w.sum()/cc.w.sum()), 'p': {}, 'p_comp': {}, 'p_all': {}}
    for v in ITEMS:
        rec['p'][v] = wdist(sub, v); rec['p_comp'][v] = wdist(comp, v); rec['p_all'][v] = wdist(cc, v)
    out['groups'][g] = rec
    # real-profile pools: two disjoint weighted samples of 100 (judge pool A, holdout B)
    idx = rng.choice(len(sub), size=min(200, len(sub)), replace=False, p=(sub.w/sub.w.sum()).values)
    for j, ii in enumerate(idx):
        r = sub.iloc[ii]
        prof_rows.append({'group': g, 'pool': 'A' if j < 100 else 'B', 'gss_year': int(r.year), 'gss_id': int(r.id), **{v: int(r[v]) for v in ITEMS}})
    print(g, rec['n'], round(rec['n_eff']), round(rec['share_weighted'],3))
json.dump(out, open('gss_groups.json','w'), indent=1)
pd.DataFrame(prof_rows).to_csv('human_profiles.csv', index=False)
cc[['year','id','w','partyid','race','relig','reborn','sex','age']+list(ITEMS)].to_pickle(D+'/gss_cc.pkl')
print('saved')

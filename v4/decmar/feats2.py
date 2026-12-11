"""Dec-Mar features per candidate patch, for every dataset. -> decmar_feats2.csv"""
import os, json, numpy as np, pandas as pd, rasterio
from rasterio import features as rf
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
W='C:/Users/Sneha/Downloads/wayanad_final/'
DS=['v3','v3b','v3c','v4/hill','v4/new5','v4/fresh5','v4/best5']
M=['11','12','01','02','03']; fwd=Transformer.from_crs('EPSG:4326','EPSG:32643',always_xy=True).transform
rows=[]
for d in DS:
    D=W+d+'/data/'; BN=json.load(open(D+'bands.json')); V=json.load(open(D+'villages.geojson'))
    C=pd.read_csv(W+d+'/outputs/cands.csv')[['id','village','feb']]
    G={f['properties']['id']:shape(f['geometry']) for f in json.load(open(W+d+'/outputs/cands.geojson'))['features']}
    for f in V['features']:
        v=f['properties']['name']; n=v.replace(' ','_')
        A={k:rasterio.open(D+f'{n}_{k}.tif') for k in ('P0','P1')}; R={k:A[k].read().astype(np.float32) for k in A}; tr=A['P0'].transform
        g=lambda k,b:R[k][BN[k].index(b)]
        inside=rf.geometry_mask([transform(fwd,shape(f['geometry']))],R['P0'].shape[1:],tr,invert=True)
        b0=np.stack([g('P0','b_'+m) for m in M]); b1=np.stack([g('P1','b_'+m) for m in M]); ok=(b0<255)&(b1<255)
        rise=np.where(ok,(b1-b0)/250,np.nan)
        with np.errstate(all='ignore'):
            drift=np.nanmedian(np.nanmedian(rise,0)[inside]); r=rise[1:5]-drift   # Dec, Jan, Feb, Mar
            dm_med=np.nanmedian(r,0); dm_max=np.nanmax(r,0); dm_mean=np.nanmean(r,0)
            dm_n=np.nansum(r>=.15,0); dm_ok=ok[1:5].sum(0); feb=rise[3]-drift
            pmd=np.array([np.nanmedian(x[inside]) for x in rise[1:5]])[:,None,None]; rp=rise[1:5]-pmd; dm_pm=np.nanmean(rp,0); dm_pm_n=np.nansum(rp>=.15,0)
        for pid in C[C.village==v].id:
            m=rf.geometry_mask([transform(fwd,G[pid])],inside.shape,tr,invert=True)
            P=lambda a: float(np.nanmean(a[m])) if m.any() else np.nan
            rows.append(dict(id=pid,ds=d,feb_chk=P(feb),dm_med=P(dm_med),dm_max=P(dm_max),dm_mean=P(dm_mean),dm_n=P(dm_n),dm_ok=P(dm_ok),dm_pm=P(dm_pm),dm_pm_n=P(dm_pm_n)))
    print(d,len(rows),flush=True)
F=pd.DataFrame(rows); F.to_csv('decmar_feats2.csv',index=False)

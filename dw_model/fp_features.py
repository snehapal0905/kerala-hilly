"""Per-patch features for FP filtering (all 614 patches + 100 blocks). -> outputs/ekm/patch_features.csv, block_features.csv"""
import json, sys, numpy as np, pandas as pd, rasterio
from rasterio.features import rasterize, geometry_mask
from shapely.geometry import shape, mapping
from shapely.ops import transform
from pyproj import Transformer
from scipy import ndimage
sys.stdout.reconfigure(encoding='utf-8')
M=json.load(open('data/extract_meta.json'))['bands']; vfc=json.load(open('data/pilot_villages.geojson'))
G={}
for f in json.load(open('outputs/ekm/patches.geojson'))['features']: G.setdefault(f['properties']['id'],[]).append(f['geometry'])
P=pd.read_csv('outputs/ekm/patches.csv'); B=pd.read_csv('outputs/ekm/blocks.csv'); out=[]; bout=[]
for f in vfc['features']:
    vn=f['properties']['village_name']; v=vn.replace(' ','_')
    A=rasterio.open('data/%s_y2025.tif'%v); a=A.read().astype('f4'); b=rasterio.open('data/%s_y2026.tif'%v).read().astype('f4')
    st=rasterio.open('data/%s_static.tif'%v).read().astype('f4'); s1=rasterio.open('data/%s_s1.tif'%v).read().astype('f4')
    s1=(s1-300)/10; s1[s1<=-29.9]=np.nan
    tr,crs=A.transform,A.crs; sh=a.shape[1:]; to=Transformer.from_crs('EPSG:4326',crs,always_xy=True).transform
    g25=lambda n:a[M['y2025'].index(n)]; g26=lambda n:b[M['y2026'].index(n)]; gs=lambda n:st[M['static'].index(n)]
    built25=g25('built_2025'); nb=ndimage.uniform_filter((built25>=0.3).astype('f4'),21)   # share of built px within ~100 m
    ob=((gs('ob_v3')>0)|(gs('ob_2023')>=.5)).astype('f4'); obn=ndimage.uniform_filter(ob,21)
    def feats(mk):
        med=lambda x:float(np.nanmedian(x[mk]))
        return dict(bare25=med(g25('bare_2025')),bare26=med(g26('bare_2026')),bsi25=med(g25('bsi_2025')),bsi26=med(g26('bsi_2026')),
            ndvi25=med(g25('ndvi_2025')),ndvi26=med(g26('ndvi_2026')),bfreq25=med(g25('built_freq_2025')),bfreq26=med(g26('built_freq_2026')),
            grass25=med(g25('grass_2025')),grass26=med(g26('grass_2026')),shrub25=med(g25('shrub_and_scrub_2025')),shrub26=med(g26('shrub_and_scrub_2026')),
            slope=med(gs('slope_deg')),vv25=med(s1[0]),vh25=med(s1[1]),vv26=med(s1[2]),vh26=med(s1[3]),
            vv_max_rise=float(np.nanmax((s1[2]-s1[0])[mk])),nbr_built=med(nb),nbr_bldg=med(obn))
    for r in P[P.village==vn].itertuples():
        geoms=[mapping(transform(to,shape(g))) for g in G[r.id]]; mk=rasterize([(g,1) for g in geoms],out_shape=sh,transform=tr).astype(bool)
        if not mk.any(): continue
        rr,cc=np.nonzero(mk); bbox=(np.ptp(rr)+1)*(np.ptp(cc)+1)
        d=feats(mk); d.update(id=r.id,fill=mk.sum()/bbox); out.append(d)
    for r in B[B.village==vn].itertuples():
        poly={'type':'Polygon','coordinates':[json.loads(r.corners)+[json.loads(r.corners)[0]]]}
        mk=rasterize([(mapping(transform(to,shape(poly))),1)],out_shape=sh,transform=tr).astype(bool); d=feats(mk); d.update(block=r.block); bout.append(d)
F=P.merge(pd.DataFrame(out),on='id'); F.to_csv('outputs/ekm/patch_features.csv',index=False); pd.DataFrame(bout).to_csv('outputs/ekm/block_features.csv',index=False)
S=pd.read_csv('outputs/ekm/label_sample_patches.csv')[['id','claude_label']]; X=F.merge(S,on='id'); X['TP']=X.claude_label.isin(['NEW building','CLEARED site / construction'])
X['dvv']=X.vv26-X.vv25; X['dvh']=X.vh26-X.vh25; X['dbsi']=X.bsi26-X.bsi25; X['dndvi']=X.ndvi26-X.ndvi25; X['dbare']=X.bare26-X.bare25; X['dbfreq']=X.bfreq26-X.bfreq25
cols=['area_m2','rise','feb_rise','trees_base','trees_now','dvv','dvh','vv_max_rise','dbsi','dndvi','dbare','dbfreq','slope','nbr_built','nbr_bldg','on_old_building_frac','fill','base_built']
pd.set_option('display.width',250); print(X.groupby('TP')[cols].median().T.round(3).to_string())
print(X[X.TP][['id','claude_label']+cols].round(2).to_string())
X.to_csv('outputs/ekm/labelled_features.csv',index=False)

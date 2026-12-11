import os, json, rasterio
from rasterio.merge import merge
D='data'; T='tiles'; V=json.load(open(D+'/villages.geojson'))
names=[f['properties']['name'] for f in V['features']][::-1]
allt=os.listdir(T)
for n in names:
    for k in ('P0','P1','static'):
        out=f'{D}/{n}_{k}.tif'
        if os.path.exists(out): continue
        fs=sorted(x for x in allt if x.startswith(n+'_'+k+'_') and x.endswith('.tif'))
        src=[rasterio.open(f'{T}/{x}') for x in fs]; arr,tr=merge(src,method='first'); prof=src[0].profile; prof.update(height=arr.shape[1],width=arr.shape[2],transform=tr,compress=None)
        prof.pop('compress',None)
        with rasterio.open(out+'.tmp.tif','w',**prof) as dst: dst.write(arr)
        for s in src: s.close()
        if not os.path.exists(out): os.replace(out+'.tmp.tif',out)
        else: os.remove(out+'.tmp.tif')
    print('merged',n,flush=True)
    if all(os.path.exists(f'{D}/{n}_P0.tif') for n in names): break

import os, json, subprocess, time
from concurrent.futures import ThreadPoolExecutor
V=[f['properties']['name'] for f in json.load(open('data/villages.geojson'))['features']]
def ready(n): return all(os.path.exists(f'data/{n}_{k}.tif') for k in ('P0','P1','static'))
def run(n):
    while not ready(n): time.sleep(15)
    time.sleep(3)
    if not os.path.exists(f'outputs/cv/{n}.csv'):
        r=subprocess.run(['python','-W','ignore','cand_one.py',n],capture_output=True,text=True); print(n,'ok' if r.returncode==0 else 'ERR '+r.stderr[-300:],flush=True)
# order: villages as they become ready (both ends)
order=[x for p in zip(V,V[::-1]) for x in p]; seen=set(); order=[x for x in order if not (x in seen or seen.add(x))]
with ThreadPoolExecutor(3) as ex: list(ex.map(run,order))
print('CANDS DONE',flush=True)

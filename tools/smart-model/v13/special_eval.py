from cohorts import Model,source,save,Path,sha
from evaluate import run
from v14_leaf import blocks
import sys
known=[s+i for s in (229000,232000,239000,249000,259000,269000) for i in range(0,500,100)]
fresh=list(range(405000,405500,100))
local=Model('finalists/local.bin')

if __name__=='__main__':
 phase=sys.argv[1]
 models={'local':local}
 if phase=='base':
  models.update(large=source('large'),v12=source('v12'))
 else:
  import json
  for k,h in json.loads(Path('special-freeze.json').read_text()).items():
   m=Model('finalists/'+k+'.bin')
   assert sha(m.path)==h and m.path.stat().st_size<=112640
   a,b,c=blocks(local.path.read_bytes().decode())
   u,v,w=blocks(m.path.read_bytes().decode())
   assert (a,b,c)==(u,v[:79],w)
   models[k]=m
 for label,seeds in [('known',known),('fresh',fresh)]:
  if phase=='base' and label=='fresh': continue
  if label=='fresh':models.update(large=source('large'),v12=source('v12'))
  d=run(models,seeds,True,'local')
  save(phase+'-'+label+'.json',d)
  print(label,flush=True)


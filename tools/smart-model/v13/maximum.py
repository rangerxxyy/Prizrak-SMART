import re
from cohorts import Model,BASE,Path,np,e,sha,save,cases,cf,json
from evaluate import run
from residual import gate
O=Model('finalists/ordered-60.bin')
assert sha(O.path)=='61bfb4ceea55897819c3c9c0eb40462f989ffb4654d029f0641a081b0cbcbd66'
def compact(tag,nodes=(),original=O):
 text=original.path.read_text()
 header,tail=text.split('tree_sizes=',1)
 blocks,footer=tail.split('end of trees',1)
 trees=['Tree='+t for t in blocks.split('Tree=')[1:]]
 trees.extend(e.serialize(n,len(original.trees)+i,True) for i,n in enumerate(nodes))
 for i,t in enumerate(trees):
  t=re.sub('(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain)=.*\n','',t)
  trees[i]=re.sub('(?m)^(threshold|leaf_value)=(.*)$',lambda m:m[1]+'='+' '.join(str(float(v)) if '.' in v else v for v in m[2].split()),t)
 p=Path('out/'+tag+'.bin')
 p.write_bytes((header+'tree_sizes='+' '.join(str(len(t)) for t in trees)+'\n\n'+''.join(trees)+'end of trees'+footer).encode())
 m=Model(p)
 assert m.tf.raw_block==O.tf.raw_block and len(m.trees)==len(trees)
 return m
def summary(models,seeds,path):
 d=run(models,seeds)
 save(path+'.json',d)
 for k,m in models.items():
  row=d[k][str(seeds[0])]
  print(k,m.path.stat().st_size,[(n,round(row['scores'][n]['ndcg'],4)) for n in ('cold','uncertainty','reliability','bulk','peak','history','stale','idle','udp')],row['counter']['peak']['mae'],row['counter']['speed']['down'])
def scaled(i,c):
 x=np.zeros((1,30));x[0,i]=c
 return float(e.T(x)[0,i])
def rules(kind):
 common=[(23,-.25,True),(23,-.01,False),(17,.002,False),(18,.003,False),(3,np.log1p(150),False),(2,np.log1p(160),False)]
 if kind=='tiny':return common+[(8,np.log1p(4/1024),False),(12,np.log1p(.01/60),True)]
 bulk=common+[(16,.5,True),(1,.5,False),(8,np.log1p(.25),True)]
 if kind=='cold':return bulk+[(0,1.5,False),(14,.001,False)]
 return bulk+[(12,np.log1p(6/60),False),(0,7.5,True)]
def train(kind,objective='robust',rounds=10,leaves=14):
 names={'cold':['cold'],'bulk':['bulk','stale','peak','history','balance'],'tiny':['uncertainty','reliability','idle','udp']}[kind]
 data=cases(151000,400)
 x=np.vstack([data[n][0] for n in names])
 t=np.expm1(x[:,12])*60
 s,f=x[:,0],x[:,1]
 rtt=np.expm1(x[:,3]); conn=np.expm1(x[:,2])
 if kind=='tiny':
  prior=(s+3)/(s+f+4)
  trust=prior-.65*np.sqrt(prior*(1-prior)/(s+f+5))
  y=.69+1.02*trust/(1+(rtt+.3*conn)/90)
 else:
  y=.84+.65/(1+t/1.5)-.034*np.log1p(t)-4*x[:,17]
 p=O.predict(x)
 eligible=np.logical_and.reduce([(x[:,i]>c)==more for i,c,more in rules(kind)])
 weight=np.ones(len(p))
 if objective=='robust':
  # Upweight worst groups and under-ranked top routes with bounded influence.
  a=e.ranking(p,y)['regret']; weight+=np.repeat(2*(a>=np.quantile(a,.9)),25)
  weight+=2*(y>np.repeat(np.quantile(y.reshape(-1,25),.88,axis=1),25))
 ids=[0,1,2,3,6,8,10,12,14,15,17,18,24]
 X=e.T(x)[:,ids]
 params=dict(objective='regression',learning_rate=.52,num_leaves=leaves,min_data_in_leaf=30,max_depth=6,num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1)
 m=e.lgb.train(params,e.lgb.Dataset(X[eligible],(y-p)[eligible],weight=weight[eligible]),num_boost_round=rounds)
 def convert(t):
  if 'leaf_value' in t:return float(round(t['leaf_value'],7))
  return ids[t['split_feature']],float(t['threshold']),convert(t['left_child']),convert(t['right_child'])
 return [gate(convert(t['tree_structure']),[(i,scaled(i,c),b) for i,c,b in rules(kind)]) for t in m.dump_model()['tree_info']]
def search():
 cold=train('cold',rounds=9)
 tiny=train('tiny',rounds=10)
 bulk=train('bulk',rounds=12)
 models={'ordered':O,'prior':compact('prior',cold+tiny),'robust':compact('robust',cold+tiny+bulk)}
 summary(models,[152000,152100],'stage1')
if __name__=='__main__':search()


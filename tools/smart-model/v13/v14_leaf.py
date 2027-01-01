"""Append-only residual trees with exact preservation of original tree blocks."""
from cohorts import Model, Path, e, np, save, sha, cases, cf
from routes import train_data, utility, selected
from maximum import scaled
from residual import gate
from evaluate import run

def blocks(raw):
    header, rest = raw.split("tree_sizes=",1)
    trees, footer = rest.split("end of trees",1)
    return header, ["Tree="+t for t in trees.split("Tree=")[1:]], footer

def main():
    Path("out").mkdir(exist_ok=True)
    base=Model("finalists/local.bin")
    assert sha(base.path)=="9ab65a79ee96807b66fec265dcd2f1b9388dad175d3fa77bbc5073c34797ac3e"
    header, original, footer=blocks(base.path.read_text())
    from cohorts import group
    known=[s for start in (229000,232000,239000,249000,259000,269000) for s in range(start,start+500,100)]
    models={"local":base}
    owners={}
    for task,gate_sets in (
        ("cold", ([(0,1.5,False),(14,.001,False),(8,np.log1p(.25),True)],)),
        ("uncertainty", ([(0,1.5,True),(0,15.5,False),(8,np.log1p(.004),False)],[(0,1.5,True),(0,89.5,False),(8,np.log1p(.004),False)])),
    ):
        training=[group(s+i,task,400) for s in (301000,301100,301200,301300) for i in (0,)]
        x=np.vstack([a for a,y in training])
        y=np.concatenate([y for a,y in training])
        p=base.predict(x)
        pg,yg=p.reshape(-1,25),y.reshape(-1,25)
        dy=yg[:,:,None]-yg[:,None,:]
        dp=pg[:,:,None]-pg[:,None,:]
        wrong=(abs(dy)>.04)&(dy*dp<=0)
        correct=(dy*dp>0)&(abs(dp)<.08)
        target=np.clip((np.where(wrong,.35*dy-dp,0).sum(2)/np.maximum(1,wrong.sum(2)+8*correct.sum(2))).ravel(),-.04,.04)
        protected=[]
        safety=[]
        for s in known:
            z,_=e.dataset(s)
            q=base.predict(z)
            safety.append(z[abs(q-.4)<.06])
            protected.extend([*[a for name,(a,y) in cases(s).items() if name != task],*[a for pair in cf(s+40,1000).values() for a in pair]])
        z=np.vstack(protected)
        safety=np.vstack(safety)
        cols=[0,1,2,3,8,10,12,14,17,18,22,24]
        for j,(gates,penalty,leaves) in enumerate((g,p,l) for g in gate_sets for p in (2,8,24) for l in (6,12)):
            target=np.clip((np.where(wrong,.35*dy-dp,0).sum(2)/np.maximum(1,wrong.sum(2)+penalty*correct.sum(2))).ravel(),-.04,.04)
            ok=selected(x,gates)
            if ok.sum()<100: continue
            m=e.lgb.train(dict(objective="regression",learning_rate=.25,num_leaves=leaves,max_depth=5,min_data_in_leaf=30,num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1),e.lgb.Dataset(e.T(x[ok])[:,cols],target[ok]),num_boost_round=1)
            tree=m.dump_model()["tree_info"][0]["tree_structure"]
            eligible=selected(z,gates)
            frozen=set(m.predict(e.T(z[eligible])[:,cols],pred_leaf=True).ravel()) if eligible.any() else set()
            safe=selected(safety,gates)
            sq=base.predict(safety[safe]) if safe.any() else np.array([])
            sl=m.predict(e.T(safety[safe])[:,cols],pred_leaf=True).ravel() if safe.any() else np.array([])
            def node(t,scale):
                if "leaf_index" in t:
                    if t["leaf_index"] in frozen: return 0.0
                    q=sq[sl==t["leaf_index"]]
                    lo=min(0.,max(-.04,float(np.max(.400001-q[q>=.4])))) if np.any(q>=.4) else -.04
                    hi=max(0.,min(.04,float(np.min(.399999-q[q<.4])))) if np.any(q<.4) else .04
                    return round(float(np.clip(float(t["leaf_value"])*scale,lo,hi)),7)
                return (cols[t["split_feature"]],float(t["threshold"]),node(t["left_child"],scale),node(t["right_child"],scale))
            for k,scale in enumerate((.0625,.125,.25)):
                n=gate(node(tree,scale),[(i,scaled(i,v),b) for i,v,b in gates])
                extra=e.serialize(n,len(original),True)
                alltrees=original+[extra]
                path=Path(f"out/v14-append-{task}-{j}-{k}.bin")
                path.write_text(header+"tree_sizes="+" ".join(str(len(t)) for t in alltrees)+"\n\n"+"".join(alltrees)+"end of trees"+footer)
                model=Model(path)
                assert blocks(path.read_text())[1][:-1]==original
                assert model.tf.raw_block==base.tf.raw_block and len(model.trees)==80
                models[f"{task}-{j}-{k}"]=model
                owners[f"{task}-{j}-{k}"]=task
    result=run(models,known,False,"local")
    decisions={}
    for k,m in models.items():
        if k=="local": continue
        failures=[]
        if m.path.stat().st_size>112640: failures.append("size")
        for s in map(str,known):
            a,b=result["local"][s],result[k][s]
            reasons=e.guard(a["legacy"],b["legacy"])
            if b["veto"] or any(b["flips"]) or b["counter"]!=a["counter"] or any(b["scores"][name]!=a["scores"][name] for name in a["scores"] if name != owners[k]): reasons.append("protection")
            for name in (owners[k],):
                for metric in ("ndcg","pair","regret","below"):
                    old,new=a["scores"][name].get(metric),b["scores"][name].get(metric)
                    if old is not None and new is not None and (new>old if metric in ("regret","below") else new<old): reasons.append(name+"."+metric)
            if reasons: failures.append(s+":"+",".join(reasons))
        deltas={metric:float(np.mean([result[k][str(s)]["scores"][owners[k]][metric]-result["local"][str(s)]["scores"][owners[k]][metric] for s in known])) for metric in ("ndcg","pair","regret")}
        decisions[k]={"improved":not failures and any(deltas[m]>0 for m in ("ndcg","pair")) or not failures and deltas["regret"]<0,"metric_deltas":deltas,"task":owners[k],"sha":sha(m.path),"bytes":m.path.stat().st_size,"failures":failures,"ad_delta":[result[k][str(s)]["legacy"]["ad"]-result["local"][str(s)]["legacy"]["ad"] for s in known]}
    save("out/v14-leaf.json",{"decisions":decisions,"results":result})
    print(decisions,flush=True)
if __name__=="__main__":
    main()

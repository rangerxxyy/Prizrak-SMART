"""Autonomous append-only SMART research. Run from v13. No release writes."""
import argparse, json, os, re, sqlite3, time, math
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--hours",type=float,default=24)
    ap.add_argument("--continuous",action="store_true")
    ap.add_argument("--trials",type=int,default=0)
    ap.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 1))
    ap.add_argument("--state",default="aee-state")
    ap.add_argument("--status",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--export-best",action="store_true")
    args=ap.parse_args()
    if args.threads<1 or args.hours<=0 or args.trials<0: ap.error("invalid resource limits")
    root=Path(args.state); root.mkdir(exist_ok=True)
    db=sqlite3.connect(root/"history.sqlite",timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS trials_v2(id INTEGER PRIMARY KEY, task TEXT, params TEXT, accepted INTEGER, reason TEXT, gain REAL, model TEXT)")
    db.commit()
    best=db.execute("SELECT model FROM trials_v2 WHERE accepted=1 ORDER BY id DESC LIMIT 1").fetchone()
    if args.status:
        print(db.execute("SELECT count(*),coalesce(sum(accepted),0) FROM trials_v2").fetchone(),best)
        for row in db.execute("SELECT task,count(*),sum(accepted),max(gain) FROM trials_v2 GROUP BY task"): print(row)
        for row in db.execute("SELECT reason,count(*) FROM trials_v2 WHERE accepted=0 GROUP BY reason ORDER BY count(*) DESC LIMIT 10"): print(row)
        return
    if args.export_best:
        import shutil
        shutil.copyfile(best[0] if best else "finalists/clock.bin",root/"Model-experimental.bin"); return
    optuna_db=root/"optuna-v2.sqlite"
    saved_trials=db.execute("SELECT count(*) FROM trials_v2").fetchone()[0]
    has_state=optuna_db.exists() or saved_trials>0
    if has_state and not args.resume:
        ap.error("state already exists; pass --resume to continue it or choose a new --state directory")
    if args.resume and not has_state:
        ap.error("cannot resume: no existing AEE state was found")
    os.environ["OMP_NUM_THREADS"]=str(max(1,args.threads))
    from cohorts import Model,e,np,group,cases,cf,sha,source
    from evaluate import run
    from v14_leaf import blocks
    from residual import gate
    from maximum import scaled
    import optuna
    frozen=Model("finalists/clock.bin")
    assert sha(frozen.path)=="55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9"
    original=blocks(frozen.path.read_text())[1]
    parent=Model(best[0]) if best else frozen
    assert blocks(parent.path.read_text())[1][:80]==original
    seeds=[s for start in (229000,232000,239000,249000,259000,269000,405000) for s in range(start,start+500,100)]
    tasks=["short","bulk","udp","idle","cold","stale","reliability","peak","balance","uncertainty","history","loss"]
    # These raw feature slots are invariant under every defined counterfactual
    # (speed, loss, peak, age and evidence). Restricting both the outer gate and
    # residual tree to them makes paired counterfactual predictions cancel exactly.
    stable_features=[1,2,3,4,5,6,7,8,9,15,16,22,23]
    study=optuna.create_study(study_name="aee-v2",storage="sqlite:///"+str((root/"optuna-v2.sqlite").resolve()),load_if_exists=True,directions=["maximize","minimize"],sampler=optuna.samplers.NSGAIISampler(seed=42))
    # Recover interrupted optimizer transactions from the committed journal.
    for t in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
        row=db.execute("SELECT accepted,gain,model,params FROM trials_v2 WHERE id=?",(t.number,)).fetchone()
        if row and row[0]:
            study.tell(t.number,[row[1],Path(row[2]).stat().st_size])
        elif row:
            checked=json.loads(row[3]).get("validated_seeds",0)
            study.tell(t.number,[-1.0+0.9*checked/len(seeds),131073])
        else:
            study.tell(t.number,state=optuna.trial.TrialState.FAIL)
    large=source("large") if Path("inputs/large.bin").exists() else None
    baseline=run({"frozen":frozen,**({"parent":parent} if best else {}),**({"large":large} if large else {})},seeds,False,reference_model=frozen)
    if not best: baseline["parent"]=baseline["frozen"]
    # Cache protected rows once rather than regenerating them for every trial.
    protected=[(cases(s),cf(s+40,1000)) for s in seeds]
    if large:
        (root/"large-comparison.json").write_text(json.dumps(baseline,default=lambda v:v.tolist(),indent=2))
    deadline=float("inf") if args.continuous else time.monotonic()+args.hours*3600
    # Learn which development seeds expose regressions earliest; all seeds remain mandatory.
    failures={seed:0 for seed in seeds}
    for (params,) in db.execute("SELECT params FROM trials_v2 WHERE accepted=0"):
        failed=json.loads(params).get("failed_seed")
        if failed in failures: failures[failed]+=1
    count=0
    while time.monotonic()<deadline and (not args.trials or count<args.trials):
        count+=1
        trial=study.ask()
        # UCB-style scheduling balances exploration and previously successful cohorts.
        history={r[0]:(r[1],r[2] or 0) for r in db.execute("SELECT task,count(*),sum(accepted) FROM trials_v2 GROUP BY task")}
        total=sum(v[0] for v in history.values())
        task=max(tasks,key=lambda k: (history.get(k,(0,0))[1]+1)/(history.get(k,(0,0))[0]+2)+math.sqrt(2*math.log(total+2)/(history.get(k,(0,0))[0]+1)))
        strategy=trial.suggest_categorical("strategy",["pairwise","top1","calibrated"])
        trial.set_user_attr("task",task)
        leaves=trial.suggest_int("leaves",3,16)
        scale=trial.suggest_float("scale",.01,.5,log=True)
        penalty=trial.suggest_float("penalty",1,16,log=True)
        feature=trial.suggest_categorical("gate_feature",[1,2,3,4,5,6,7,8,9,15,16,22,23])
        side=trial.suggest_categorical("gate_side",[True,False])
        quantile=trial.suggest_float("gate_quantile",.1,.9)
        idx=trial.number
        operation=trial.suggest_categorical("operation",["append","mutate","prune"])
        if len(parent.trees)==80: operation="append"
        elif len(parent.trees)>=96 and operation=="append": operation="mutate"
        trial.set_user_attr("effective_operation",operation)
        x,y=group(710000+idx,task,400)
        p=parent.predict(x)
        cut=float(np.quantile(x[:,feature],quantile))
        eligible=(x[:,feature]>cut)==side
        if eligible.sum()<100:
            side=not side
            eligible=(x[:,feature]>cut)==side
        trial.set_user_attr("effective_gate_side",side)
        checked=0
        seed_gains={}
        failed_seed=None
        trial_start=time.monotonic()
        reason=""; gain=0.; accepted=False; path=root/f"candidate-{idx}.bin"
        try:
            if operation=="append":
                if eligible.sum()<100: raise ValueError("insufficient gate coverage")
                pg,yg=p.reshape(-1,25),y.reshape(-1,25)
                dy=yg[:,:,None]-yg[:,None,:]; dp=pg[:,:,None]-pg[:,None,:]
                wrong=(abs(dy)>.05)&(dy*dp<=0)
                target=np.clip(np.where(wrong,.35*dy-dp,0).sum(2)/np.maximum(1,wrong.sum(2)+penalty*((dy*dp>0)&(abs(dp)<.08)).sum(2)),-.05,.05).ravel()
                if strategy=="top1":
                    winner=yg.argmax(1); chosen=pg.argmax(1)
                    correction=np.zeros_like(pg)
                    rows=np.where(yg[np.arange(len(yg)),winner]-yg[np.arange(len(yg)),chosen]>.005)[0]
                    correction[rows,winner[rows]]=.05
                    correction[rows,chosen[rows]]=-.05
                    target=correction.ravel()
                elif strategy=="calibrated":
                    # Fit relative utility within groups, not absolute score calibration.
                    target=np.clip(((yg-yg.mean(1,keepdims=True))-(pg-pg.mean(1,keepdims=True))).ravel(),-.05,.05)
                target[abs(p-.4)<.08]=0.
                # Train the target task together with zero-residual examples from
                # every other cohort. This teaches the residual to stay neutral outside
                # its intended workload instead of discovering cross-task regressions
                # only after the expensive acceptance pass.
                guard_parts=[]
                for j,guard_task in enumerate(tasks):
                    if guard_task==task:
                        continue
                    gx,_=group(720000+idx*100+j,guard_task,80)
                    guard_parts.append(gx)
                train_x=np.vstack([x,*guard_parts])
                train_y=np.concatenate([target,np.zeros(sum(len(gx) for gx in guard_parts),dtype=np.float64)])
                train_w=np.concatenate([np.ones(len(x),dtype=np.float64),np.full(sum(len(gx) for gx in guard_parts),0.5,dtype=np.float64)])
                train_eligible=(train_x[:,feature]>cut)==side
                if train_eligible.sum()<100: raise ValueError("insufficient balanced gate coverage")
                tx=e.T(train_x)[:,stable_features]
                m=e.lgb.train(dict(objective="regression",learning_rate=1.,num_leaves=leaves,max_depth=5,min_data_in_leaf=30,num_threads=args.threads,deterministic=True,force_col_wise=True,verbosity=-1),e.lgb.Dataset(tx[train_eligible],train_y[train_eligible],weight=train_w[train_eligible]),num_boost_round=1)
                tree=m.dump_model()["tree_info"][0]["tree_structure"]
                if "leaf_value" in tree: raise ValueError("constant tree")
                # Protect paired counterfactuals without freezing every leaf merely
                # because an unrelated task visits it. A counterfactual pair is unchanged
                # when both rows either miss the gate or land in the same active leaf.
                # If only one row is gated, or the pair reaches different leaves, freeze
                # the affected active leaf/leaves. Other-task regressions are checked
                # explicitly by the full per-task metric gates below and on fresh seeds.
                frozen_leaves=set()
                for _cohorts,counters in protected:
                    for left,right in counters.values():
                        # Fail closed if a future counterfactual starts modifying a
                        # feature used by the residual expert or its outer gate.
                        np.testing.assert_array_equal(
                            e.T(left)[:,stable_features],e.T(right)[:,stable_features]
                        )
                        left_ok=(left[:,feature]>cut)==side
                        right_ok=(right[:,feature]>cut)==side
                        np.testing.assert_array_equal(left_ok,right_ok)
                        # Identical transformed inputs and gate membership imply identical
                        # leaf IDs in a deterministic tree. No duplicate prediction needed.
                leaf_cursor=[0]
                def node(t):
                    if "leaf_value" in t:
                        leaf_id=int(t.get("leaf_index",leaf_cursor[0]))
                        leaf_cursor[0]+=1
                        return 0. if leaf_id in frozen_leaves else round(float(t["leaf_value"])*scale,8)
                    if "split_feature" not in t:
                        raise ValueError("unrecognized LightGBM tree node")
                    return (stable_features[t["split_feature"]],float(t["threshold"]),node(t["left_child"]),node(t["right_child"]))
                if len(frozen_leaves)>=m.dump_model()["tree_info"][0]["num_leaves"]: raise ValueError("all leaves protected")
                h,b,f=blocks(parent.path.read_text())
                n=gate(node(tree),[(feature,scaled(feature,cut),side)])
                if not any(abs(float(v))>0 for v in re.search(r"(?m)^leaf_value=(.*)$",e.serialize(n,len(b),True))[1].split()): raise ValueError("zero residual")
                extra=e.serialize(n,len(b),True)
                extra=re.sub(r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain|shrinkage)=.*\n","",extra)
                b.append(extra)
            else:
                h,b,f=blocks(parent.path.read_text())
                slot=80+trial.suggest_int("mutation_slot",0,15)%(len(b)-80)
                if operation=="prune":
                    del b[slot]
                    b=[re.sub(r"(?m)^Tree=\d+$",f"Tree={i}",t) if i>=80 else t for i,t in enumerate(b)]
                else:
                    factor=trial.suggest_float("mutation_factor",.5,1.5)
                    b[slot]=re.sub(r"(?m)^leaf_value=(.*)$",lambda m:"leaf_value="+" ".join(format(float(v)*factor,".17g") for v in m[1].split()),b[slot])
            payload=(h+"tree_sizes="+" ".join(str(len(t)) for t in b)+"\n\n"+"".join(b)+"end of trees"+f).encode()
            # Atomic candidate write: an interrupted process must never leave a partial model.
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp,path)
            candidate=Model(path)
            assert blocks(path.read_text())[1][:80]==original
            assert candidate.tf.raw_block==frozen.tf.raw_block
            if path.stat().st_size>131072 or len(b)>96: raise ValueError("resource budget")
            # Structural inference budget: no more than +15% mean comparisons and
            # no more than six additional worst-case tree decisions vs frozen Clock.
            probe=x[:min(2000,len(x))]
            base_cost=frozen.cost(probe)
            candidate_cost=candidate.cost(probe)
            if candidate_cost["mean_comparisons"]>base_cost["mean_comparisons"]*1.15:
                raise ValueError("inference mean-comparison budget")
            if candidate_cost["max_path_bound"]>base_cost["max_path_bound"]+6:
                raise ValueError("inference worst-path budget")
            def check(s,ref,a,c):
                legacy_bad=e.guard(a["legacy"],c["legacy"])
                if legacy_bad:
                    raise ValueError("legacy guard "+str(s)+": "+",".join(legacy_bad))
                if c["veto"]:
                    raise ValueError("frozen-reference veto "+str(s)+": "+",".join(c["veto"]))
                if c["flips"]!=a["flips"]:
                    raise ValueError("threshold flips "+str(s)+": "+str(a["flips"])+" -> "+str(c["flips"]))
                # Counterfactual pairs are protected structurally; compare aggregate
                # floating metrics with a tiny numeric tolerance, not dict equality.
                for counter_name,old_metrics in a["counter"].items():
                    new_metrics=c["counter"].get(counter_name)
                    if new_metrics is None:
                        raise ValueError("counterfactual set changed: "+counter_name)
                    for metric,old_value in old_metrics.items():
                        new_value=new_metrics.get(metric)
                        if new_value is None or not math.isclose(old_value,new_value,rel_tol=1e-9,abs_tol=1e-12):
                            raise ValueError("counterfactual guard "+str(s)+": "+counter_name+"."+metric)
                for name,metrics in a["scores"].items():
                    for k,v in metrics.items():
                        w=c["scores"][name][k]
                        if v is None or w is None:
                            if v!=w: raise ValueError("undefined metric")
                        elif (w>v if k in ("regret","below") else w<v): raise ValueError(name+"."+k)
                z,_=e.dataset(s)
                if np.any((ref.predict(z)<.4)!=(candidate.predict(z)<.4)): raise ValueError("threshold")
            # Fast screening before full development suite.
            for subset in ([seed] for seed in sorted(seeds,key=lambda seed:-failures[seed])):
                result=run({"candidate":candidate},subset,False,reference_model=frozen)
                for s in subset:
                    failed_seed=s
                    key=str(s); c=result["candidate"][key]
                    for name,ref in (("frozen",frozen),("parent",parent)):
                        check(s,ref,baseline[name][key],c)
                    seed_gains[s]=baseline["parent"][key]["scores"][task]["regret"]-c["scores"][task]["regret"]
                    checked+=1
                    failed_seed=None
            gain=math.fsum(seed_gains[s] for s in seeds)/len(seeds)
            if gain<=1e-8 and not (operation=="prune" and gain>=0): raise ValueError("no meaningful regret gain")
            # Rotating development challenge, not a final holdout.
            fresh=[810000+idx*1000,810100+idx*1000]
            rr=run({"parent":parent,"frozen":frozen,"candidate":candidate},fresh,False,reference_model=frozen)
            for s in fresh:
                for name,ref in (("frozen",frozen),("parent",parent)):
                    check(s,ref,rr[name][str(s)],rr["candidate"][str(s)])
            accepted=True; reason="development pass"
        except (ValueError,AssertionError) as ex:
            reason=str(ex) or "assertion"
            gain=0.  # partial validation is not a comparable gain
            if failed_seed is not None: failures[failed_seed]+=1
        if accepted:
            final=root/(sha(path)+".bin"); os.replace(path,final)
        else:
            path.unlink(missing_ok=True); final=None
        db.execute("INSERT INTO trials_v2 VALUES(?,?,?,?,?,?,?)",(idx,task,json.dumps({**trial.params,"task":task,"effective_operation":operation,"effective_gate_side":side,"validated_seeds":checked,"failed_seed":failed_seed,"elapsed_seconds":time.monotonic()-trial_start}),int(accepted),reason,gain,str(final) if final else None)); db.commit()
        if accepted:
            study.tell(trial,[gain,final.stat().st_size])
            parent=Model(final); baseline["parent"]=run({"parent":parent},seeds,False,reference_model=frozen)["parent"]
        else:
            study.tell(trial,[-1.0+0.9*checked/len(seeds),131073])
        print(idx,task,accepted,reason,gain,f"validated={checked}/{len(seeds)}",flush=True)
        if count%10==0: print("scheduler",history,flush=True)

if __name__=="__main__":
    try: main()
    except KeyboardInterrupt: print("Stopped; completed trials are saved.")

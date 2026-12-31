import sys,json,time,statistics
from pathlib import Path
import numpy as np
import v12_short_transfer as v

def audit(path):
    m=v.lgb.Booster(model_file=str(path))
    trees=m.dump_model()["tree_info"]
    def depth(n):
        return 0 if "leaf_value" in n else 1+max(depth(n["left_child"]),depth(n["right_child"]))
    x=v.T(v.cohort(812311,"short",25000)[0])
    m.predict(x,num_threads=1)
    samples=[]
    for _ in range(7):
        t=time.perf_counter_ns()
        m.predict(x,num_threads=1)
        samples.append((time.perf_counter_ns()-t)/len(x))
    return dict(bytes=Path(path).stat().st_size,trees=len(trees),
                leaves=sum(t["num_leaves"] for t in trees),
                max_depth=max(depth(t["tree_structure"]) for t in trees),
                batch_ns_per_row=statistics.median(samples),samples=samples),trees

if __name__=="__main__":
    base,bt=audit(v.base)
    report={"baseline":base}
    if len(sys.argv)>2:
        cand,ct=audit(sys.argv[2])
        report["candidate"]=cand
        report["frozen_trees_identical"]=bt==ct[:len(bt)]
        report["size_budget_pass"]=cand["bytes"]<=110*1024
        report["tree_budget_pass"]=cand["trees"]<=64
        assert report["frozen_trees_identical"]
        assert report["size_budget_pass"] and report["tree_budget_pass"]
    report["limitations"]="Python batch timing only; not Go single inference or ARM64 retained heap."
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

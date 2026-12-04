import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

def paired_bootstrap(y, predictions, baseline='logistic', candidate='selected_optimized', repeats=2000, seed=42):
    # Both models evaluated on identical resampled rows. Class-stratified bootstrap
    # conditions on the observed class counts; assumes rows represent independent cases.
    y=np.asarray(y,dtype=int)
    a=np.asarray(predictions[baseline]['prob']); b=np.asarray(predictions[candidate]['prob'])
    at=predictions[baseline]['threshold']; bt=predictions[candidate]['threshold']
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    rng=np.random.default_rng(seed)
    def f1(y,p,t): return f1_score(y,p>=t,zero_division=0)
    def ap(y,p,t): return average_precision_score(y,p)
    rows=[]
    for label, metric in [('f1',f1),('average_precision',ap)]:
        diffs=[]; va=[]; vb=[]
        for _ in range(repeats):
            ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
            x=metric(y[ix],a[ix],at); z=metric(y[ix],b[ix],bt)
            va.append(x); vb.append(z); diffs.append(z-x)
        lo,hi=np.quantile(diffs,[.025,.975]); alo,ahi=np.quantile(va,[.025,.975]); blo,bhi=np.quantile(vb,[.025,.975])
        rows.append(dict(metric=label,baseline=baseline,candidate=candidate,baseline_score=metric(y,a,at),candidate_score=metric(y,b,bt),
             baseline_ci_low=alo,baseline_ci_high=ahi,candidate_ci_low=blo,candidate_ci_high=bhi,
             difference=metric(y,b,bt)-metric(y,a,at),difference_ci_low=lo,difference_ci_high=hi,
             excludes_zero=bool(lo>0 or hi<0),bootstrap_repeats=repeats))
    return pd.DataFrame(rows)

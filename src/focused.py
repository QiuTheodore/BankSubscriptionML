"""Feature selection and segment-specific decisions, using only the 11 raw inputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score, precision_recall_curve, auc, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
from .config import FEATURES, NUMERIC, CATEGORICAL, TARGET, RAW, MODELS, RESULTS, SEED
from .preprocess_data import clean_frame, read_csv
from .train_models import threshold_for_f1
from .advanced_features import CatBoostAdapter

OUT=RESULTS/'focused'; SAVED=MODELS/'focused'

def groups(X):
    return (X['poutcome'].astype(str)!='unknown').to_numpy(dtype=int)

def make_model(kind, features, jobs=4, quick=False):
    nums=[f for f in features if f in NUMERIC]; cats=[f for f in features if f in CATEGORICAL]
    if kind=='cat':
        # Select raw named columns; native categorical handling, no derived inputs.
        return Pipeline([('select', RawSelector(features)),('model',CatBoostAdapter(dict(iterations=10 if quick else 450,depth=5,learning_rate=.05,l2_leaf_reg=6,thread_count=jobs,verbose=False,allow_writing_files=False,random_seed=SEED)))])
    steps=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
    if kind=='lr': steps.append(('scale',StandardScaler()))
    pre=ColumnTransformer([('num',Pipeline(steps),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)],sparse_threshold=0)
    if kind=='hist': model=HistGradientBoostingClassifier(max_iter=8 if quick else 180,max_leaf_nodes=15,learning_rate=.07,l2_regularization=3,min_samples_leaf=15 if quick else 30,early_stopping=False,random_state=SEED)
    elif kind=='rf': model=RandomForestClassifier(n_estimators=8 if quick else 240,max_depth=12,min_samples_leaf=10,max_features=.6,n_jobs=jobs,random_state=SEED)
    elif kind=='lr': model=LogisticRegression(max_iter=1200,random_state=SEED)
    else: raise ValueError(kind)
    return Pipeline([('pre',pre),('model',model)])

from sklearn.base import BaseEstimator, TransformerMixin
class RawSelector(TransformerMixin,BaseEstimator):
    def __init__(self, features): self.features=features
    def fit(self,X,y=None): return self
    def transform(self,X): return X[list(self.features)].copy()

class Segmented:
    def __init__(self,base,experts,shrink): self.base=base; self.experts=experts; self.shrink=shrink
    def predict_proba(self,X):
        p=self.base.predict_proba(X)[:,1].copy(); g=groups(X)
        for k,m in self.experts.items():
            ix=np.flatnonzero(g==k)
            if len(ix): p[ix]=(1-self.shrink)*p[ix]+self.shrink*m.predict_proba(X.iloc[ix])[:,1]
        return np.column_stack([1-p,p])

class Blend:
    def __init__(self,a,b,w): self.a=a; self.b=b; self.w=w
    def predict_proba(self,X): return self.w*self.a.predict_proba(X)+(1-self.w)*self.b.predict_proba(X)

def threshold_groups(y,p,g):
    """Maximize pooled F1 exactly over the attainable group decisions via fractional programming."""
    choices=[]
    for k in (0,1):
        ix=np.flatnonzero(g==k); order=ix[np.argsort(-p[ix],kind='stable')]
        s=p[order]; ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1] if len(s) else np.array([],int)
        t=np.r_[2.0,s[ends]]; n=np.r_[0,ends+1]; tp=np.r_[0,np.cumsum(y[order])[ends]]
        choices.append((t,n,tp))
    r=0.; selected=[0,0]
    for _ in range(100):
        selected=[int(np.argmax(2*tp-r*n)) for t,n,tp in choices]
        new=2*sum(c[2][i] for c,i in zip(choices,selected))/(y.sum()+sum(c[1][i] for c,i in zip(choices,selected)))
        if abs(new-r)<1e-12: break
        r=new
    return tuple(float(c[0][i]) for c,i in zip(choices,selected))

def decision(p,g,t):
    return p>= (np.asarray(t)[g] if isinstance(t,(tuple,list)) else t)

def score(y,p,g,t): return float(f1_score(y,decision(p,g,t),zero_division=0))

def oof(kind,fs,X,y,cv,jobs,quick,importance=False,seg=False):
    p=np.empty(len(y)); expert=np.empty(len(y)); ranks=[]; g=groups(X)
    for fold,(tr,te) in enumerate(cv):
        with threadpool_limits(limits=jobs):
            m=make_model(kind,fs,jobs,quick).fit(X.iloc[tr],y[tr]); p[te]=m.predict_proba(X.iloc[te])[:,1]
            if importance:
                baseline=average_precision_score(y[te],p[te]); rng=np.random.default_rng(SEED+fold)
                for f in fs:
                    for repeat in range(2 if quick else 3):
                        z=X.iloc[te].copy(); z[f]=rng.permutation(z[f].to_numpy()); q=m.predict_proba(z)[:,1]
                        ranks.append(dict(feature=f,fold=fold,repeat=repeat,ap_drop=baseline-average_precision_score(y[te],q)))
            if seg:
                expert[te]=p[te]
                for k in (0,1):
                    a=tr[g[tr]==k]; b=te[g[te]==k]
                    if len(b) and min(np.bincount(y[a],minlength=2))>=5:
                        e=make_model(kind,fs,jobs,quick).fit(X.iloc[a],y[a]); expert[b]=e.predict_proba(X.iloc[b])[:,1]
    return p,expert,pd.DataFrame(ranks)

def fit(kind,fs,X,y,jobs,quick,shrink=0):
    with threadpool_limits(limits=jobs):
        base=make_model(kind,fs,jobs,quick).fit(X,y)
        if not shrink: return base
        g=groups(X); experts={}
        for k in (0,1):
            a=np.flatnonzero(g==k)
            if min(np.bincount(y[a],minlength=2))>=5: experts[k]=make_model(kind,fs,jobs,quick).fit(X.iloc[a],y[a])
        return Segmented(base,experts,shrink)

def evaluate(records,df,name,repeats=2000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=OUT/name; out.mkdir(parents=True,exist_ok=True)
    X=df[FEATURES]; y=df[TARGET].to_numpy(); g=groups(X)
    if len(np.unique(y))<2: raise ValueError('Both outcome classes required')
    rows=[]; details=[]; pred={}; table=pd.DataFrame({'actual':y,'history_known':g}); fig,ax=plt.subplots(figsize=(8,5))
    for n,r in records.items():
        p=r['estimator'].predict_proba(X)[:,1]; h=decision(p,g,r['threshold']); pred[n]=(p,h)
        pp,rr,_=precision_recall_curve(y,p); ax.plot(rr,pp,label=n)
        for k in (-1,0,1):
            ix=np.ones(len(y),bool) if k==-1 else g==k
            if not ix.any(): continue
            a,b,c=y[ix],p[ix],h[ix]
            row=dict(model=n,group=['unknown','known'][k] if k>=0 else 'all',n=len(a),positive_rate=a.mean(),precision=precision_score(a,c,zero_division=0),recall=recall_score(a,c,zero_division=0),f1=f1_score(a,c,zero_division=0),average_precision=average_precision_score(a,b) if a.sum() else np.nan,contact_rate=c.mean())
            if k==-1: rows.append({**row,'pr_auc_trapezoid':auc(rr,pp)})
            else: details.append(row)
        table[n+'_score']=p; table[n+'_prediction']=h.astype(int)
    ax.axhline(y.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'pr_curve.png',dpi=150); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False); pd.DataFrame(details).to_csv(out/'group_metrics.csv',index=False); table.to_csv(out/'predictions.csv',index=False)
    rng=np.random.default_rng(SEED); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0); stats=[]
    for n in records:
        if n=='selected': continue
        p,h=pred[n]; q,j=pred['selected']; diffs=[]
        for _ in range(repeats):
            ix=np.r_[rng.choice(pos,len(pos),True),rng.choice(neg,len(neg),True)]
            diffs.append([f1_score(y[ix],j[ix],zero_division=0)-f1_score(y[ix],h[ix],zero_division=0),average_precision_score(y[ix],q[ix])-average_precision_score(y[ix],p[ix])])
        for col,metric in enumerate(['f1','average_precision']):
            lo,hi=np.quantile(np.array(diffs)[:,col],[.025,.975]); stats.append(dict(baseline=n,candidate='selected',metric=metric,delta=float(metrics.loc[metrics.model=='selected',metric].iloc[0]-metrics.loc[metrics.model==n,metric].iloc[0]),ci_low=lo,ci_high=hi,excludes_zero=bool(lo>0 or hi<0),note='Exploratory, unadjusted; assumes independent rows' if name=='validation' else 'Unadjusted; assumes independent rows'))
    pd.DataFrame(stats).to_csv(out/'bootstrap.csv',index=False)
    print(metrics[['model','precision','recall','f1','average_precision']].to_string(index=False),flush=True)
    return metrics

def run(path=RAW,jobs=4,quick=False,folds=4,repeats=2000):
    global OUT,SAVED
    if quick: OUT=RESULTS/'focused_smoke'; SAVED=MODELS/'focused_smoke'
    OUT.mkdir(parents=True,exist_ok=True); SAVED.mkdir(parents=True,exist_ok=True)
    frame=clean_frame(read_csv(path).drop_duplicates()); train,val=train_test_split(frame,test_size=.2,random_state=SEED,stratify=frame[TARGET]); train=train.reset_index(drop=True)
    X=train[FEATURES]; y=train[TARGET].to_numpy(); g=groups(X); cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=SEED).split(X,y))
    rows=[]; cache={}; specs={}
    def add(name,p,spec):
        cache[name]=p; specs[name]=spec
        for mode,t in [('global',threshold_for_f1(y,p)),('group',threshold_groups(y,p,g))]:
            rows.append(dict(name=name,mode=mode,threshold=t,f1=score(y,p,g,t),average_precision=average_precision_score(y,p),features='|'.join(spec.get('features',[]))))
        print(name, 'OOF F1',round(max(r['f1'] for r in rows if r['name']==name),4),flush=True)
        pd.DataFrame(rows).to_csv(OUT/'search.csv',index=False)
    print('Cross-fold permutation importance and all-feature baseline',flush=True)
    p,e,imp=oof('hist',FEATURES,X,y,cv,jobs,quick,True,True); imp.to_csv(OUT/'permutation_folds.csv',index=False)
    rank=imp.groupby('feature').ap_drop.agg(['mean','std']).sort_values('mean',ascending=False); rank.to_csv(OUT/'feature_importance.csv'); order=rank.index.tolist()
    for w in (0,.5,1): add(f'hist_all_seg{w}',(1-w)*p+w*e,dict(kind='hist',features=FEATURES,shrink=w))
    subsets={'all':FEATURES,**{f'top{k}':order[:k] for k in (3,5,7,9)}}
    # Drop each raw feature independently, with all other settings fixed.
    for f in FEATURES:
        fs=[x for x in FEATURES if x!=f]; name='drop_'+f
        p,_,_=oof('hist',fs,X,y,cv,jobs,quick); add(name,p,dict(kind='hist',features=fs,shrink=0))
    # Rank-derived subsets and fixed, predeclared business hypotheses.
    subsets.update(history=['poutcome','pdays','previous','balance','age','housing','loan'],financial=['age','balance','housing','loan','default','job'])
    for label,fs in subsets.items():
        for kind in ('hist','cat','lr') if label in ('all','top5','top7','top9') else ('hist',):
            if kind=='hist' and label=='all': continue
            p,e,_=oof(kind,fs,X,y,cv,jobs,quick,seg=True)
            for w in (0,.5,1): add(f'{kind}_{label}_seg{w}',(1-w)*p+w*e,dict(kind=kind,features=fs,shrink=w))
    # Blend top distinct non-blend candidates, with weights and thresholds selected on OOF.
    bestnames=list(dict.fromkeys(r['name'] for r in sorted(rows,key=lambda r:(r['f1'],r['average_precision']),reverse=True)))[:4]
    import itertools
    for a,b in itertools.combinations(bestnames,2):
        for w in (.25,.5,.75): add(f'blend_{a}_{b}_{w}',w*cache[a]+(1-w)*cache[b],dict(members=[a,b],weight=w))
    best=max(rows,key=lambda r:(r['f1'],r['average_precision'])); print('Chosen on training OOF:',best,flush=True)
    pd.DataFrame([r for r in rows if r['name'].startswith('drop_') or r['name']=='hist_all_seg0']).to_csv(OUT/'drop_one.csv',index=False)
    fitted={}
    def refit(name):
        if name not in fitted:
            s=specs[name]
            fitted[name]=Blend(*(refit(n) for n in s['members']),s['weight']) if 'members' in s else fit(s['kind'],s['features'],X,y,jobs,quick,s['shrink'])
        return fitted[name]
    baseline='lr_all_seg0'; br=next(r for r in rows if r['name']==baseline and r['mode']=='global')
    records={'selected':dict(estimator=refit(best['name']),threshold=best['threshold']), 'logistic_optimized':dict(estimator=refit(baseline),threshold=br['threshold']), 'logistic_default':dict(estimator=refit(baseline),threshold=.5)}
    records['random_forest']=dict(estimator=fit('rf',FEATURES,X,y,jobs,quick),threshold=.5)
    for name,path,key in [('v1_reference',MODELS/'selected_optimized.joblib',None),('v2_reference',MODELS/'advanced'/'records.joblib','selected_optimized')]:
        if path.exists() and not quick:
            try:
                r=joblib.load(path); records[name]=r[key] if key else r
            except Exception as exc: print('Reference unavailable:',name,exc,flush=True)
    joblib.dump(records,SAVED/'records.joblib',compress=3)
    meta={'selected':best,'spec':specs[best['name']],'rank':order,'quick':quick,'note':'OOF search and rank reuse training folds, hence selection scores optimistic; validation previously inspected, development-only. No new original features.'}
    (SAVED/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8'); pd.DataFrame({'actual':y,'group':g,'selected_score':cache[best['name']]}).to_csv(OUT/'selected_oof.csv',index=False)
    evaluate(records,val,'validation',repeats)
    return meta

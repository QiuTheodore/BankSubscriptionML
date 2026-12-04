"""Training-only OOF search, model blending, calibration, and locked evaluation."""
import json, hashlib, itertools, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .config import FEATURES, TARGET, SEED, MODELS, RESULTS, RAW
from .preprocess_data import clean_frame, read_csv
from .train_models import threshold_for_f1
from .advanced_candidates import candidates
from .advanced_features import BlendedEstimator, CalibratedEstimator

ADV_MODELS=MODELS/'advanced'
ADV_RESULTS=RESULTS/'advanced'

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')

def split_data(path):
    raw=read_csv(path); frame=clean_frame(raw.drop_duplicates())
    train,val=train_test_split(frame,test_size=.2,random_state=SEED,stratify=frame[TARGET])
    train=train.reset_index(drop=True); val=val.reset_index(drop=True)
    # Same split as V1 for comparison; identical profiles can represent different people.
    overlap=int(pd.util.hash_pandas_object(val[FEATURES],index=False).isin(pd.util.hash_pandas_object(train[FEATURES],index=False)).sum())
    write_json(ADV_RESULTS/'data_audit.json',dict(raw_rows=len(raw),clean_rows=len(frame),train_rows=len(train),validation_rows=len(val),train_positive_rate=float(train[TARGET].mean()),validation_positive_rate=float(val[TARGET].mean()),features=FEATURES,matching_feature_profiles_across_split=overlap,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),note='Same V1 split; no customer IDs or dates available to verify customer-level or temporal independence. Previously viewed validation is development-only.'))
    return train,val

def scores(y,p):
    t=threshold_for_f1(y,p)
    return dict(threshold=float(t),f1=float(f1_score(y,p>=t,zero_division=0)),average_precision=float(average_precision_score(y,p)),f1_at_half=float(f1_score(y,p>=.5,zero_division=0)))

def sort_key(row): return row['f1'],row['average_precision']

def oof_predict(estimator,X,y,splits,jobs):
    p=np.full(len(y),np.nan)
    for tr,te in splits:
        m=clone(estimator)
        with threadpool_limits(limits=jobs):
            m.fit(X.iloc[tr],y[tr]); p[te]=m.predict_proba(X.iloc[te])[:,1]
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError('Invalid OOF scores')
    return p

def search_blends(y,preds,winners):
    """Prespecified simple blend grid; all weights and thresholds selected on training OOF."""
    top=[r['name'] for r in sorted(winners,key=sort_key,reverse=True)[:5]]
    rows=[]
    def add(names,weights):
        p=sum(w*preds[n] for n,w in zip(names,weights))
        rows.append(dict(name='blend_' + '_'.join(names)+'_'+'_'.join(str(w) for w in weights),members=names,weights=weights,**scores(y,p)))
    for a,b in itertools.combinations(top,2):
        for w in [.25,.5,.75]: add([a,b],[w,1-w])
    for k in range(3,len(top)+1): add(top[:k],[1/k]*k)
    return rows

def calibrate(estimator,p,y):
    # Calibrate after selection. This monotonic sigmoid does not introduce external labels.
    cal=LogisticRegression(C=1.0,max_iter=1000).fit(CalibratedEstimator.logit(p),y)
    return CalibratedEstimator(estimator,cal),cal.predict_proba(CalibratedEstimator.logit(p))[:,1]

def train_advanced(train, val, jobs=4, quick=False, folds=4, bootstrap=2000):
    from .advanced_eval import evaluate_advanced
    ADV_MODELS.mkdir(parents=True,exist_ok=True); ADV_RESULTS.mkdir(parents=True,exist_ok=True)
    # Exclude generated model binaries from Git without modifying the user's root .gitignore.
    (ADV_MODELS/'.gitignore').write_text('*.joblib\n',encoding='utf-8')
    X=train[FEATURES]; y=train[TARGET].to_numpy()
    cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=SEED).split(X,y))
    specs,unavailable=candidates(jobs,SEED,quick)
    if unavailable: print('Optional model packages unavailable:',', '.join(unavailable),flush=True)
    print(f'{len(specs)} candidates × {folds} folds = {len(specs)*folds} fits, then refit family winners.',flush=True)
    byname={s['name']:s for s in specs}; rows=[]; preds={}; failures=[]
    for i,s in enumerate(specs,1):
        print(f'[{i}/{len(specs)}] {s["name"]} ({s["family"]}, engineered={s["engineered"]})',flush=True)
        start=time.perf_counter()
        try:
            p=oof_predict(s['estimator'],X,y,cv,jobs)
        except Exception as exc:
            failures.append(dict(name=s['name'],family=s['family'],error=repr(exc)))
            write_json(ADV_RESULTS/'failed_candidates.json',failures)
            print(f'FAILED {s["name"]}: {exc}',flush=True)
            if s['family'] in ('logistic','random_forest','hist_gradient'): raise
            continue
        preds[s['name']]=p
        r=dict(name=s['name'],family=s['family'],engineered=s['engineered'],settings=json.dumps(s['settings'],default=str),seconds=time.perf_counter()-start,**scores(y,p))
        rows.append(r); pd.DataFrame(rows).sort_values(['f1','average_precision'],ascending=False).to_csv(ADV_RESULTS/'cv_search.csv',index=False)
        print(f'    OOF F1={r["f1"]:.4f} AP={r["average_precision"]:.4f} threshold={r["threshold"]:.4f}',flush=True)
    write_json(ADV_RESULTS/'failed_candidates.json',failures)
    ablations=[]
    for raw in [r for r in rows if not r['engineered']]:
        for eng in [r for r in rows if r['engineered'] and r['family']==raw['family'] and r['settings']==raw['settings']]:
            ablations.append(dict(family=raw['family'],raw_candidate=raw['name'],engineered_candidate=eng['name'],raw_oof_f1=raw['f1'],engineered_oof_f1=eng['f1'],delta_f1=eng['f1']-raw['f1'],raw_oof_ap=raw['average_precision'],engineered_oof_ap=eng['average_precision'],delta_ap=eng['average_precision']-raw['average_precision']))
    pd.DataFrame(ablations,columns=['family','raw_candidate','engineered_candidate','raw_oof_f1','engineered_oof_f1','delta_f1','raw_oof_ap','engineered_oof_ap','delta_ap']).to_csv(ADV_RESULTS/'feature_ablation.csv',index=False)
    winners=[max([r for r in rows if r['family']==family],key=sort_key) for family in sorted(set(r['family'] for r in rows))]
    pd.DataFrame(winners).to_csv(ADV_RESULTS/'family_winners.csv',index=False)
    blends=search_blends(y,preds,winners)
    pd.DataFrame(blends).to_csv(ADV_RESULTS/'ensemble_search.csv',index=False)
    single=max(winners,key=sort_key); blend=max(blends,key=sort_key) if blends else None
    best=blend if blend and sort_key(blend)>sort_key(single) else single
    print('Selected by OOF:',best['name'],flush=True)
    # Refit winners on all training rows, never the validation or external set.
    fitted={}; records={}
    for r in winners:
        name=r['name']; print('Refit',name,flush=True)
        with threadpool_limits(limits=jobs): fitted[name]=clone(byname[name]['estimator']).fit(X,y)
        records[r['family']+'_cv']={'estimator':fitted[name],'threshold':r['threshold']}
    # Fixed raw logistic default and matched optimized LR baseline for fair comparison.
    with threadpool_limits(limits=jobs): baseline=clone(byname['lr_0']['estimator']).fit(X,y)
    records['logistic_baseline']={'estimator':baseline,'threshold':.5}
    if blend:
        e=BlendedEstimator([fitted[n] for n in blend['members']],blend['weights'])
        records['best_blend']={'estimator':e,'threshold':blend['threshold']}
    if 'members' in best:
        final_raw=BlendedEstimator([fitted[n] for n in best['members']],best['weights'])
        final_oof=sum(w*preds[n] for n,w in zip(best['members'],best['weights']))
    else:
        final_raw=fitted[best['name']]; final_oof=preds[best['name']]
    calibrated,cal_oof=calibrate(final_raw,final_oof,y)
    final_scores=scores(y,cal_oof)
    records['selected_optimized']={'estimator':calibrated,'threshold':final_scores['threshold']}
    # Keep V1 files intact. Store all records together so shared estimators are not duplicated.
    metadata=dict(selected=best['name'],members=best.get('members',[best['name']]),weights=best.get('weights',[1.0]),threshold=final_scores['threshold'],training_oof=final_scores,folds=folds,quick_mode=quick,seed=SEED,features=FEATURES,candidates_attempted=len(specs),candidates_succeeded=len(rows),optional_missing=unavailable,failed_candidates=failures,model_names=list(records),selection='Maximum training OOF positive F1; AP breaks ties; threshold and sigmoid calibration fitted on training OOF. OOF selection scores optimistic. V1 validation previously viewed.',source_audit=json.loads((ADV_RESULTS/'data_audit.json').read_text(encoding='utf-8')))
    joblib.dump(records,ADV_MODELS/'records.joblib',compress=3)
    write_json(ADV_MODELS/'metadata.json',metadata)
    fold_ids=np.full(len(y),-1,dtype=int)
    for i,(_,te) in enumerate(cv): fold_ids[te]=i
    pd.DataFrame({'actual':y,'fold':fold_ids,'selected_raw_score':final_oof,'selected_calibrated_score':cal_oof}).to_csv(ADV_RESULTS/'selected_training_oof.csv',index=False)
    # Previous V1 validation-selected model is a development reference only.
    ref=MODELS/'selected_optimized.joblib'
    if ref.exists() and not quick:
        try:
            records_eval={**records,'v1_selected_reference':joblib.load(ref)}
        except Exception as exc:
            print(f'Could not load V1 reference: {exc}',flush=True); records_eval=records
    else: records_eval=records
    evaluate_advanced(records_eval,val,'validation',bootstrap)
    print('Saved V2:',ADV_MODELS,flush=True)
    print('V2 selected threshold:',final_scores['threshold'],flush=True)
    print('Validation is development-only, not the independent final evaluation.',flush=True)
    return metadata

def load_advanced():
    return joblib.load(ADV_MODELS/'records.joblib'),json.loads((ADV_MODELS/'metadata.json').read_text(encoding='utf-8'))

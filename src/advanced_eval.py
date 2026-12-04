"""Evaluation of frozen records; never choose a model or threshold on these data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_score,recall_score,f1_score,average_precision_score,precision_recall_curve,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,brier_score_loss,auc,roc_auc_score)
from .config import FEATURES,TARGET,RAW,RESULTS
from .preprocess_data import read_csv,clean_frame
from .statistical_analysis import paired_bootstrap
from .advanced_train import ADV_RESULTS,write_json

def evaluate_advanced(records,df,name,repeats=2000):
    if df[TARGET].nunique()!=2: raise ValueError('Evaluation requires both outcome classes')
    out=ADV_RESULTS/name; out.mkdir(parents=True,exist_ok=True)
    X=df[FEATURES]; y=df[TARGET].to_numpy(); table=pd.DataFrame({'row':np.arange(len(y)),'actual':y}); pred={}; rows=[]
    fig,ax=plt.subplots(figsize=(10,6))
    for model,r in records.items():
        p=r['estimator'].predict_proba(X)[:,1]; t=r['threshold']; h=p>=t
        if not np.isfinite(p).all(): raise ValueError(f'Nonfinite scores: {model}')
        pp,rr,_=precision_recall_curve(y,p); tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
        rows.append(dict(model=model,threshold=t,n=len(y),positive_rate=y.mean(),precision=precision_score(y,h,zero_division=0),recall=recall_score(y,h,zero_division=0),f1=f1_score(y,h,zero_division=0),average_precision=average_precision_score(y,p),pr_auc_trapezoid=auc(rr,pp),roc_auc=roc_auc_score(y,p),accuracy=accuracy_score(y,h),brier=brier_score_loss(y,p),contact_rate=h.mean(),tn=tn,fp=fp,fn=fn,tp=tp))
        table[model+'_score']=p; table[model+'_prediction']=h.astype(int); pred[model]={'prob':p,'threshold':t}
        ax.plot(rr,pp,label=model,linewidth=2.5 if model=='selected_optimized' else 1.1)
        if model in ('selected_optimized','logistic_baseline','random_forest_cv','v1_selected_reference'):
            f,a=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y,h,labels=[0,1],display_labels=['No','Yes'],ax=a,colorbar=False); a.set_title(model); f.tight_layout(); f.savefig(out/f'confusion_{model}.png',dpi=160); plt.close(f)
    ax.axhline(y.mean(),ls='--',color='gray',label='prevalence'); ax.set(xlabel='Recall',ylabel='Precision',title=f'Precision-recall: {name}'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'precision_recall_curve.png',dpi=160); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False); table.to_csv(out/'predictions.csv',index=False)
    ax=metrics.sort_values('f1').set_index('model')[['f1','average_precision','precision','recall']].plot.barh(figsize=(10,7)); ax.set_xlim(0,1); ax.set_title(f'Model comparison: {name}'); ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=160); plt.close(ax.figure)
    comparisons=[]
    for baseline in ('logistic_baseline','logistic_cv','random_forest_cv'):
        if baseline in pred: comparisons.append(paired_bootstrap(y,pred,baseline=baseline,candidate='selected_optimized',repeats=repeats))
    if comparisons:
        stat=pd.concat(comparisons,ignore_index=True)
        stat['interpretation']=('Exploratory development validation; previously viewed; unadjusted intervals' if name=='validation' else 'Synthetic diagnostic only; not evidence of real performance' if name=='synthetic' else 'Independent evaluation conditional on verified provenance and independent sampling; unadjusted intervals')
        stat.to_csv(out/'statistical_results.csv',index=False)
    # Frozen top-K analysis (descriptive, not a change to selected threshold).
    p=pred['selected_optimized']['prob']; order=np.argsort(-p,kind='stable'); lift=[]
    for frac in [.05,.1,.2,.3,.5,1]:
        n=max(1,int(np.ceil(frac*len(y)))); positives=int(y[order[:n]].sum()); rate=positives/n
        lift.append(dict(contact_fraction=n/len(y),contacts=n,subscribers_found=positives,precision=rate,recall=positives/y.sum(),lift=rate/y.mean()))
    pd.DataFrame(lift).to_csv(out/'marketing_lift.csv',index=False)
    print(f'\n{name.upper()} results (frozen thresholds):\n'+metrics[['model','precision','recall','f1','average_precision','pr_auc_trapezoid']].to_string(index=False),flush=True)
    return metrics

def independent_data(path,provenance,raw=RAW):
    meta=json.loads(Path(provenance).read_text(encoding='utf-8'))
    required=['source','collection_method','collection_date','label_verification','permission','sampling_unit','independence_statement']
    if meta.get('data_kind')!='independent_real' or any(not isinstance(meta.get(k),str) or not meta[k].strip() or 'TODO' in meta[k].upper() for k in required): raise ValueError('Completed, truthful real-data provenance required. Generated data belongs in synthetic evaluation.')
    df=clean_frame(read_csv(path)); orig=clean_frame(read_csv(raw))
    matches=int(pd.util.hash_pandas_object(df[FEATURES+[TARGET]],index=False).isin(pd.util.hash_pandas_object(orig[FEATURES+[TARGET]],index=False)).sum())
    write_json(ADV_RESULTS/'independent_test'/'provenance_audit.json',dict(rows=len(df),exact_matching_feature_label_rows=matches,provenance=meta,note='Source declaration is not proof; investigate any matches and verify source independence.'))
    if matches: print(f'WARNING: {matches} feature+label rows match UCI; check provenance before reporting.',flush=True)
    return df

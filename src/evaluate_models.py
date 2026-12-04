import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, average_precision_score,
    precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay, auc, brier_score_loss)
from .config import FEATURES, TARGET, RESULTS, RAW
from .preprocess_data import read_csv, clean_frame
from .statistical_analysis import paired_bootstrap

def evaluate(records, df, name, repeats=2000):
    if df[TARGET].nunique()!=2: raise ValueError('Evaluation requires both verified outcome classes.')
    out=RESULTS/name; out.mkdir(parents=True,exist_ok=True)
    X,y=df[FEATURES],df[TARGET].to_numpy()
    rows=[]; pred={}; table=pd.DataFrame({'row':np.arange(len(df)), 'actual':y})
    fig,ax=plt.subplots(figsize=(8,5))
    for model,r in records.items():
        p=r['estimator'].predict_proba(X)[:,1]; t=r['threshold']; h=(p>=t).astype(int)
        precision,recall,_=precision_recall_curve(y,p)
        tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
        rows.append(dict(model=model,n=len(y),positive_rate=y.mean(),threshold=t,accuracy=accuracy_score(y,h),
            precision=precision_score(y,h,zero_division=0),recall=recall_score(y,h,zero_division=0),f1=f1_score(y,h,zero_division=0),
            average_precision=average_precision_score(y,p),pr_auc_trapezoid=auc(recall,precision),brier=brier_score_loss(y,p),
            tn=tn,fp=fp,fn=fn,tp=tp,contact_rate=h.mean()))
        table[model+'_probability']=p; table[model+'_prediction']=h
        pred[model]={'prob':p,'threshold':t}
        ax.plot(recall,precision,label=model)
        if model in ['logistic','random_forest','selected_optimized']:
            f,a=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y,h,labels=[0,1],display_labels=['no','yes'],ax=a,colorbar=False)
            a.set_title(model); f.tight_layout(); f.savefig(out/f'confusion_{model}.png',dpi=150); plt.close(f)
    ax.axhline(y.mean(),ls='--',color='gray',label='prevalence'); ax.set(xlabel='Recall',ylabel='Precision',title=f'PR curves: {name}'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/'precision_recall_curve.png',dpi=150); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False); table.to_csv(out/'predictions.csv',index=False)
    ax=metrics.set_index('model')[['precision','recall','f1','average_precision']].plot.bar(figsize=(11,5),ylim=(0,1),rot=25); ax.set_title(name); ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=150); plt.close(ax.figure)
    # Only plot threshold sweeps on development validation; avoid test-driven threshold tuning.
    if name=='validation':
        p=pred['selected_optimized']['prob']; ts=np.linspace(.01,.99,99)
        sweep=pd.DataFrame([{'threshold':t,'f1':f1_score(y,p>=t,zero_division=0),'precision':precision_score(y,p>=t,zero_division=0),'recall':recall_score(y,p>=t,zero_division=0)} for t in ts]); sweep.to_csv(out/'threshold_analysis.csv',index=False)
        ax=sweep.set_index('threshold').plot(); ax.axvline(records['selected_optimized']['threshold'],ls='--'); ax.set_ylabel('Score'); ax.figure.tight_layout(); ax.figure.savefig(out/'threshold_analysis.png',dpi=150); plt.close(ax.figure)
    stats=paired_bootstrap(y,pred,candidate='selected_optimized',repeats=repeats)
    # Direct comparison of proposal models, distinct from selected pipeline comparison.
    stats=pd.concat([stats,paired_bootstrap(y,pred,candidate='random_forest',repeats=repeats)],ignore_index=True)
    stats['interpretation']='Exploratory; model/threshold selected on this set' if name=='validation' else ('Synthetic stress test only; no real-world inference' if name=='synthetic' else 'Conditional on independent sampling and provenance; unadjusted 95% intervals')
    stats.to_csv(out/'statistical_results.csv',index=False)
    print(f'\n{name.upper()} metrics:\n',metrics[['model','precision','recall','f1','average_precision','pr_auc_trapezoid']].to_string(index=False),flush=True)
    return metrics

def external_frame(path, provenance, raw=RAW):
    # Metadata is an auditable user declaration, not proof of authenticity.
    meta=json.loads(Path(provenance).read_text(encoding='utf-8'))
    required=['source','collection_method','collection_date','label_verification','permission','sampling_unit','independence_statement']
    if meta.get('data_kind')!='independent_real' or any(not isinstance(meta.get(k),str) or not meta[k].strip() or 'TODO' in meta[k].upper() for k in required):
        raise ValueError('Provide completed real-data provenance JSON; see docs/DATA_COLLECTION.md. Synthetic data cannot be passed as independent real data.')
    df=clean_frame(read_csv(path)); orig=clean_frame(read_csv(raw))
    overlap=int(pd.util.hash_pandas_object(df[FEATURES+[TARGET]],index=False).isin(pd.util.hash_pandas_object(orig[FEATURES+[TARGET]],index=False)).sum())
    audit={'rows':len(df),'matching_feature_label_rows_with_uci':overlap,'note':'Exact matching is a warning, not proof of overlap or independence. Confirm source-level independence.', 'provenance':meta}
    out=RESULTS/'independent_test'; out.mkdir(parents=True,exist_ok=True)
    (out/'provenance_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if overlap: print(f'WARNING: {overlap} external rows match UCI feature+label combinations; investigate source independence before reporting.',flush=True)
    return df

import argparse
from pathlib import Path
import pandas as pd
import joblib
from src import focused as f
from src.config import RAW, FEATURES
from src.preprocess_data import clean_frame,read_csv

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['train','predict','external','synthetic']); p.add_argument('--data',type=Path); p.add_argument('--provenance',type=Path); p.add_argument('--jobs',type=int,default=4); p.add_argument('--quick',action='store_true'); p.add_argument('--out',type=Path,default=Path('v3_predictions.csv')); a=p.parse_args()
    if a.jobs<1: p.error('jobs must be >=1')
    if a.command=='train': f.run(a.data or RAW,a.jobs,a.quick,2 if a.quick else 4,20 if a.quick else 2000); return
    if not a.data: p.error('--data required')
    records=joblib.load(f.SAVED/'records.joblib')
    if a.command=='predict':
        X=clean_frame(read_csv(a.data),False)[FEATURES]; r=records['selected']; prob=r['estimator'].predict_proba(X)[:,1]; pd.DataFrame({'subscription_score':prob,'prediction':f.decision(prob,f.groups(X),r['threshold']).astype(int)}).to_csv(a.out,index=False); print('Saved',a.out); return
    if a.command=='external':
        import json
        if not a.provenance: p.error('--provenance required')
        meta=json.loads(a.provenance.read_text(encoding='utf-8')); keys=['source','collection_method','collection_date','label_verification','permission','sampling_unit','independence_statement']
        if meta.get('data_kind')!='independent_real' or any(not isinstance(meta.get(k),str) or not meta[k].strip() or 'TODO' in meta[k].upper() for k in keys): p.error('Truthful independent real data provenance required')
        df=clean_frame(read_csv(a.data)); orig=clean_frame(read_csv(RAW)); cols=FEATURES+['y']; matches=int(pd.util.hash_pandas_object(df[cols],index=False).isin(pd.util.hash_pandas_object(orig[cols],index=False)).sum()); out=f.OUT/'independent_test'; out.mkdir(parents=True,exist_ok=True); (out/'provenance.json').write_text(json.dumps({'source':meta,'matching_rows':matches,'note':'Source declaration does not prove independence'},indent=2),encoding='utf-8')
        if matches: print('WARNING: matching UCI rows:',matches)
        f.evaluate(records,df,'independent_test'); return
    f.evaluate(records,clean_frame(read_csv(a.data)),'synthetic'); print('Synthetic diagnostic only, not real-world evaluation')
if __name__=='__main__': main()

"""Run from the original BankSubscriptionML root. Existing V1 files stay unchanged."""
import argparse
from pathlib import Path
from src.config import RAW,FEATURES
from src.download_data import download
from src.preprocess_data import clean_frame,read_csv
from src.advanced_train import split_data,train_advanced,load_advanced
from src.advanced_eval import evaluate_advanced,independent_data

def main():
    p=argparse.ArgumentParser(description='BankSubscriptionML V2: full advanced training and frozen evaluation')
    p.add_argument('command',choices=['train','external','synthetic','predict'],nargs='?',default='train')
    p.add_argument('--data',type=Path); p.add_argument('--provenance',type=Path); p.add_argument('--jobs',type=int,default=4); p.add_argument('--folds',type=int,default=4); p.add_argument('--bootstrap',type=int); p.add_argument('--quick',action='store_true',help='Smoke test only; do not report these results'); p.add_argument('--out',type=Path,default=Path('v2_predictions.csv'))
    a=p.parse_args(); repeats=a.bootstrap if a.bootstrap is not None else (20 if a.quick else 2000)
    if a.jobs<1 or a.folds<2 or repeats<10: p.error('jobs >=1, folds >=2, bootstrap >=10 required')
    if a.command=='train':
        if a.quick: print('WARNING: quick mode is a smoke test and overwrites V2 outputs; never use for final experiments.')
        train,val=split_data(a.data or download()); train_advanced(train,val,a.jobs,a.quick,2 if a.quick else a.folds,repeats); return
    if a.data is None: p.error('--data required')
    records,meta=load_advanced()
    if meta['quick_mode']: print('WARNING: saved V2 models are smoke-test models only.')
    if a.command=='predict':
        import pandas as pd
        X=clean_frame(read_csv(a.data),False)[FEATURES]; r=records['selected_optimized']; prob=r['estimator'].predict_proba(X)[:,1]
        pd.DataFrame({'subscription_score':prob,'prediction':(prob>=r['threshold']).astype(int),'threshold':r['threshold']}).to_csv(a.out,index=False); print('Saved',a.out); return
    if a.command=='external':
        if not a.provenance: p.error('external requires --provenance')
        if meta['quick_mode']: p.error('Run full training before real evaluation')
        df=independent_data(a.data,a.provenance); evaluate_advanced(records,df,'independent_test',repeats)
    else:
        df=clean_frame(read_csv(a.data)); evaluate_advanced(records,df,'synthetic',repeats); print('Synthetic results are not real-world performance.')

if __name__=='__main__': main()

import argparse
from pathlib import Path
from src.config import RAW
from src.download_data import download
from src.preprocess_data import prepare, read_csv, clean_frame
from src.data_analysis import analyze
from src.train_models import train_models, select_and_save, load_models
from src.evaluate_models import evaluate, external_frame

def main():
    p=argparse.ArgumentParser(description='Bank subscription prediction research pipeline')
    p.add_argument('command',choices=['train','external','synthetic','download','inspect'],nargs='?',default='train')
    p.add_argument('--data',type=Path,default=None,help='CSV path; default for train is data/raw/bank-full.csv')
    p.add_argument('--provenance',type=Path,help='Required for external evaluation')
    p.add_argument('--quick',action='store_true',help='Reduced search and bootstrap for smoke testing; rerun without this for final experiments')
    p.add_argument('--jobs',type=int,default=2,help='Parallel workers; use 1 if memory constrained')
    p.add_argument('--bootstrap',type=int,default=None)
    args=p.parse_args(); repeats=args.bootstrap if args.bootstrap is not None else (100 if args.quick else 2000)
    if repeats<10 or args.jobs<1: p.error('bootstrap must be >=10 and jobs >=1')
    if args.command=='download': download(args.data or RAW); return
    if args.command=='inspect':
        from src.inspect_data import inspect
        inspect(args.data or RAW); return
    if args.command=='train':
        if args.data is None: path=download()
        else: path=args.data
        train,val=prepare(path); analyze(train)
        records=select_and_save(train_models(train,quick=args.quick,jobs=args.jobs),val,quick=args.quick)
        evaluate(records,val,'validation',repeats)
        print('Training complete. Results in results/validation; this is not the final independent evaluation.')
    else:
        if not args.data: p.error('--data is required')
        records,meta=load_models()
        if args.command=='external':
            if not args.provenance: p.error('--provenance is required for independent real data')
            df=external_frame(args.data,args.provenance)
            evaluate(records,df,'independent_test',repeats)
        else:
            df=clean_frame(read_csv(args.data)); evaluate(records,df,'synthetic',repeats)
            print('Synthetic test results are not evidence of real-world performance.')

if __name__=='__main__': main()

import argparse
import pandas as pd
import joblib
from .config import MODELS, FEATURES
from .preprocess_data import clean_frame, read_csv

def predict(frame):
    r=joblib.load(MODELS/'selected_optimized.joblib')
    X=clean_frame(frame,require_label=False)[FEATURES]
    prob=r['estimator'].predict_proba(X)[:,1]
    return pd.DataFrame({'subscription_score':prob,'prediction':(prob>=r['threshold']).astype(int),'threshold':r['threshold']})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--out',default='predicted_customers.csv'); a=p.parse_args()
    predict(read_csv(a.csv)).to_csv(a.out,index=False); print(f'Saved {a.out}')

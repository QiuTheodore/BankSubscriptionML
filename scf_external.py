"""Exploratory cross-domain CD acquisition evaluation; not campaign-response ground truth.
Run from BankSubscriptionML root: python scf_external.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, average_precision_score, auc, roc_auc_score
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'scf_external'
DATA = ROOT / 'data' / 'external' / 'scf'
FEATURES = ['age', 'marital', 'education', 'housing']
COLS = ['yy1','y1','x3719','p3719','x14','x8023','x5901','x723']
SEED = 42


def prepare_scf(path):
    with pd.io.stata.StataReader(path) as reader:
        names = {k.lower(): k for k in reader.variable_labels()}
    missing = set(COLS) - set(names)
    if missing:
        raise ValueError(f'Missing SCF columns: {sorted(missing)}')
    raw = pd.read_stata(path, columns=[names[c] for c in COLS], convert_categoricals=False)
    raw.columns = raw.columns.str.lower()
    if raw[['yy1','y1']].isna().any().any() or raw[['yy1','y1']].duplicated().any():
        raise ValueError('Invalid or duplicate household/record identifiers')
    raw = raw.sort_values(['yy1','y1']).copy()
    if not raw.groupby('yy1').size().eq(5).all():
        raise ValueError('Expected exactly five records per household')
    # Rank within household, with consistency check on the original record IDs.
    raw['implicate'] = raw.groupby('yy1').cumcount() + 1
    suffix = raw.y1.astype('int64') % 10
    if not suffix.eq(raw.implicate).all():
        raise ValueError('Unexpected Y1 suffixes; inspect original IDs before assigning implicates')
    # Predetermined eligibility, no filtering based on model scores.
    df = raw.loc[raw.x3719.eq(5) & raw.p3719.isin([1,5])].copy()
    eligible = df.groupby('implicate').size().to_dict()
    df['age'] = df.x14.where(df.x14.between(18,95))
    # Coarse binary marital status; exclude cohabitation/ambiguous codes rather than guessing.
    df['marital'] = df.x8023.map({1:'married',3:'not_married',4:'not_married',5:'not_married',6:'not_married'})
    # Educational attainment proxy; years of schooling are not identical to UCI's categories.
    df['education'] = df.x5901.map({**{i:'primary' for i in [-1,*range(1,7)]}, **{i:'secondary' for i in range(7,13)}, **{i:'tertiary' for i in range(13,18)}})
    # Mortgage / land contract on primary residence, narrower than a general housing loan.
    df['housing'] = df.x723.map({1:'yes',2:'yes',5:'no',0:'no'})
    df['y'] = df.p3719.eq(1).astype(int)
    missing_features = df[FEATURES].isna().sum().to_dict()
    df = df.dropna(subset=FEATURES).copy()
    audit = {'raw_rows':len(raw),'households':raw.yy1.nunique(),'eligible_per_implicate':eligible,'unmapped_feature_counts_across_implicates':missing_features,'retained_per_implicate':df.groupby('implicate').size().to_dict(),'positive_per_implicate':df.groupby('implicate').y.sum().to_dict()}
    return df[['yy1','y1','implicate','x3719','p3719',*FEATURES,'y']], audit


def prepare_uci(path):
    df = pd.read_csv(path, sep=';')
    if 'age' not in df.columns:
        df = pd.read_csv(path)
    df = df.drop_duplicates().copy()
    df['marital'] = df.marital.map({'married':'married','divorced':'not_married','single':'not_married'})
    df['education'] = df.education.where(df.education.isin(['primary','secondary','tertiary']))
    df['housing'] = df.housing.where(df.housing.isin(['yes','no']))
    df['age'] = pd.to_numeric(df.age, errors='coerce').where(lambda s:s.between(18,95))
    df['y'] = df.y.map({'yes':1,'no':0})
    return df.dropna(subset=FEATURES+['y'])[FEATURES+['y']].copy()


def pipeline(estimator):
    pre = ColumnTransformer([('age',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),['age']),('categories',OneHotEncoder(handle_unknown='ignore',sparse_output=False),FEATURES[1:])])
    return make_pipeline(pre,estimator)


def threshold(y,p):
    pr,re,t = precision_recall_curve(y,p)
    f = np.divide(2*pr[:-1]*re[:-1],pr[:-1]+re[:-1],out=np.zeros(len(t)),where=(pr[:-1]+re[:-1])>0)
    return float(t[np.argmax(f)])


def metrics(y,p,t):
    pred = p>=t
    pr,re,_ = precision_recall_curve(y,p)
    return dict(n=len(y),positives=int(np.sum(y)),positive_rate=float(np.mean(y)),threshold=t,precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),average_precision=average_precision_score(y,p),pr_auc_trapezoid=auc(re,pr),roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,contact_rate=float(np.mean(pred)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    uci = prepare_uci(ROOT/'data/raw/bank-full.csv')
    train,val = train_test_split(uci,test_size=.2,stratify=uci.y,random_state=SEED)
    cv = StratifiedKFold(4,shuffle=True,random_state=SEED)
    candidates = {'logistic':LogisticRegression(max_iter=2000,random_state=SEED),'random_forest':RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=25,n_jobs=4,random_state=SEED)}
    frozen={}; rows=[]
    for name,est in candidates.items():
        print('Training',name,flush=True)
        model=pipeline(est)
        p=cross_val_predict(model,train[FEATURES],train.y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
        t=threshold(train.y,p)
        f=f1_score(train.y,p>=t)
        model.fit(train[FEATURES],train.y)
        frozen[name]={'model':model,'threshold':t,'oof_f1':f}
        rows.append(dict(model=name,split='UCI_internal_validation',**metrics(val.y,model.predict_proba(val[FEATURES])[:,1],t)))
    selected=max(frozen,key=lambda k:frozen[k]['oof_f1'])
    joblib.dump(frozen,OUT/'shared_feature_models.joblib')
    pd.DataFrame(rows).to_csv(OUT/'uci_metrics.csv',index=False)
    print('Selected using UCI OOF only:',selected,flush=True)
    # SCF is not used for model selection, fitting, or threshold optimization.
    scf,audit=prepare_scf(DATA/'p09pi6.dta')
    audit.update({'selected_model':selected,'features':FEATURES,'source':'https://www.federalreserve.gov/econres/scf_2009p.htm','codebook':'https://www.federalreserve.gov/econres/files/codebk2009p.txt','target':'2007 non-holder to 2009 holder; not campaign response','primary_implicate':1,'survey_weights_used':False,'note':'Unweighted exploratory cross-domain analysis. Implicates are evaluated separately; their range is sensitivity, not a confidence interval. Household-level proxies and population differences remain.'})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,default=lambda x:int(x)),encoding='utf-8')
    print(json.dumps(audit,indent=2,default=lambda x:int(x)))
    scf.loc[scf.implicate.eq(1)].to_csv(DATA/'scf_external_test.csv',index=False)
    rows=[]; preds=[]
    for i,part in scf.groupby('implicate'):
        for name,record in frozen.items():
            p=record['model'].predict_proba(part[FEATURES])[:,1]; t=record['threshold']
            rows.append(dict(model=name,selected_on_uci=name==selected,implicate=i,**metrics(part.y,p,t)))
            preds.append(pd.DataFrame({'yy1':part.yy1,'implicate':i,'model':name,'y':part.y,'score':p,'prediction':(p>=t).astype(int)}))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'scf_metrics_by_implicate.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(OUT/'scf_predictions.csv',index=False)
    print('\nSCF primary results (implicate 1):\n',result[result.implicate.eq(1)].to_string(index=False))
    print('\nImputation sensitivity (F1):\n',result.groupby('model').f1.agg(['min','max','mean']).to_string())
    print('Exploratory transfer evaluation only; not verified marketing-response evaluation.')

if __name__=='__main__':
    main()

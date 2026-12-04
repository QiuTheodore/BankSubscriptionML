"""Deterministic, pre-campaign-only feature engineering and serializable estimators."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import FEATURES, CATEGORICAL, NUMERIC

class FeatureBuilder(TransformerMixin, BaseEstimator):
    def __init__(self, engineered=True):
        self.engineered = engineered
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        x = X[FEATURES].copy()
        for c in NUMERIC:
            x[c] = pd.to_numeric(x[c], errors='coerce').astype(float)
        for c in CATEGORICAL:
            x[c] = x[c].fillna('unknown').astype(str)
        if not self.engineered:
            return x
        age, bal, days, prev = (x[c] for c in ('age','balance','pdays','previous'))
        x['age_group'] = pd.cut(age, [0,24,34,44,54,64,120], include_lowest=True).astype('string').fillna('unknown').astype(str)
        x['balance_group'] = pd.cut(bal, [-np.inf,-.01,0,100,500,1500,5000,np.inf]).astype('string').fillna('unknown').astype(str)
        x['signed_log_balance'] = np.sign(bal)*np.log1p(np.abs(bal))
        x['age_squared'] = age**2
        x['negative_balance'] = (bal<0).astype(float)
        x['zero_balance'] = (bal==0).astype(float)
        x['loan_count'] = (x['housing']=='yes').astype(float)+(x['loan']=='yes').astype(float)
        x['known_previous_contact'] = ((days>=0)|(prev>0)).astype(float)
        x['prior_success'] = (x['poutcome']=='success').astype(float)
        x['days_since_prior'] = days.where(days>=0,np.nan)
        x['log_previous'] = np.log1p(prev)
        x['contact_recency'] = pd.cut(days, [-1.01,-.5,30,90,180,365,np.inf]).astype('string').fillna('unknown').astype(str)
        x['job_education'] = x['job']+'|'+x['education']
        x['job_marital'] = x['job']+'|'+x['marital']
        x['loan_history'] = x['housing']+'|'+x['loan']+'|'+x['poutcome']
        return x

class NativeCategoryFrame(TransformerMixin, BaseEstimator):
    """CatBoost sees named categorical columns; all fit-time statistics stay in the fold."""
    def fit(self,X,y=None): return self
    def transform(self,X): return X

class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    def __init__(self, params=None): self.params=params
    def fit(self,X,y):
        from catboost import CatBoostClassifier
        cat=X.select_dtypes(exclude='number').columns.tolist()
        self.model_=CatBoostClassifier(**(self.params or {}))
        self.model_.fit(X,y,cat_features=cat)
        self.classes_=np.array([0,1]); return self
    def predict_proba(self,X): return self.model_.predict_proba(X)
    def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)

class BlendedEstimator:
    """A fixed weighted probability-score ensemble; selection uses training OOF only."""
    def __init__(self, estimators, weights):
        self.estimators=estimators; self.weights=np.asarray(weights,dtype=float); self.classes_=np.array([0,1])
    def predict_proba(self,X):
        p=sum(w*m.predict_proba(X)[:,1] for w,m in zip(self.weights,self.estimators))
        p=np.clip(p,0,1); return np.column_stack((1-p,p))

class CalibratedEstimator:
    """Sigmoid calibrator fitted only on training out-of-fold predictions."""
    def __init__(self, estimator, calibrator):
        self.estimator=estimator; self.calibrator=calibrator; self.classes_=np.array([0,1])
    @staticmethod
    def logit(p):
        p=np.clip(np.asarray(p),1e-6,1-1e-6)
        return (np.log(p)-np.log1p(-p)).reshape(-1,1)
    def predict_proba(self,X):
        p=self.estimator.predict_proba(X)[:,1]
        return self.calibrator.predict_proba(self.logit(p))

def pipeline(model, engineered=True, scale=False, native=False):
    steps=[('features',FeatureBuilder(engineered))]
    if not native:
        nums=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
        if scale: nums.append(('scale',StandardScaler()))
        prep=ColumnTransformer([('num',Pipeline(nums),make_column_selector(dtype_include=np.number)),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32),make_column_selector(dtype_exclude=np.number))], sparse_threshold=0)
        steps.append(('preprocess',prep))
    steps.append(('model',model))
    return Pipeline(steps)

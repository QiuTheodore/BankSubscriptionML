import json
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import precision_recall_curve
from .config import FEATURES, TARGET, SEED, MODELS, RESULTS
from .preprocess_data import preprocess

def threshold_for_f1(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = np.divide(2*precision[:-1]*recall[:-1], precision[:-1]+recall[:-1], out=np.zeros_like(thresholds), where=(precision[:-1]+recall[:-1])>0)
    return float(thresholds[np.argmax(f1)]) if len(thresholds) else .5

def pipe(model, scale=False):
    return Pipeline([('preprocess', preprocess(scale)), ('model', model)])

def train_models(train, quick=False, jobs=2):
    X, y = train[FEATURES], train[TARGET]
    n = 35 if quick else 160
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    candidates = {
        'dummy': pipe(DummyClassifier(strategy='prior')),
        'logistic': pipe(LogisticRegression(max_iter=1500, random_state=SEED), True),
        'logistic_weighted': pipe(LogisticRegression(max_iter=1500, class_weight='balanced', random_state=SEED), True),
        'random_forest': pipe(RandomForestClassifier(n_estimators=n, random_state=SEED, n_jobs=jobs)),
        'random_forest_weighted': pipe(RandomForestClassifier(n_estimators=n, class_weight='balanced', random_state=SEED, n_jobs=jobs)),
    }
    search = RandomizedSearchCV(pipe(RandomForestClassifier(random_state=SEED, n_jobs=1)),
      {'model__n_estimators':[n, n*2], 'model__max_depth':[8,14,22,None], 'model__min_samples_leaf':[1,3,8,15], 'model__max_features':['sqrt',.5], 'model__class_weight':[None,'balanced']},
      n_iter=2 if quick else 8, scoring='average_precision', cv=cv, n_jobs=jobs, random_state=SEED, refit=True, verbose=1, error_score='raise')
    MODELS.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, model in candidates.items():
        print(f'Training {name}...', flush=True)
        model.fit(X,y)
        records[name]={'estimator':model,'threshold':.5}
    print('Tuning random forest...', flush=True)
    search.fit(X,y)
    candidates['random_forest_tuned']=search.best_estimator_
    records['random_forest_tuned']={'estimator':search.best_estimator_, 'threshold':.5}
    pd.DataFrame(search.cv_results_).to_csv(RESULTS/'rf_search.csv', index=False)
    (RESULTS/'rf_best_params.json').write_text(json.dumps(search.best_params_,indent=2),encoding='utf-8')
    # Threshold is selected on the separate development validation set by main.py;
    # no external test data is passed into this function.
    return records

def select_and_save(records, val, quick=False):
    from sklearn.metrics import f1_score, average_precision_score
    X,y=val[FEATURES],val[TARGET]
    choices=[]
    for name, r in records.items():
        if name=='dummy': continue
        p=r['estimator'].predict_proba(X)[:,1]
        t=threshold_for_f1(y,p)
        choices.append((float(f1_score(y,p>=t)),float(average_precision_score(y,p)),name,t))
    score, ap, name,t=max(choices)
    records['selected_optimized']={'estimator':records[name]['estimator'],'threshold':t}
    for key, r in records.items():
        joblib.dump(r, MODELS/f'{key}.joblib', compress=3)
    metadata={'selected_model':name,'threshold':t,'validation_f1_at_selected_threshold':score,
              'validation_average_precision':ap,'selection':'Highest positive-class validation F1 after per-model threshold optimization; ties by average precision.',
              'quick_mode':quick,'features':FEATURES,'model_names':list(records),'seed':SEED}
    (MODELS/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Selected:',metadata,flush=True)
    return records

def load_models():
    metadata=json.loads((MODELS/'metadata.json').read_text(encoding='utf-8'))
    return {name:joblib.load(MODELS/f'{name}.joblib') for name in metadata['model_names']},metadata

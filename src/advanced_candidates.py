"""Fixed search space. No validation/test labels enter candidate definition."""
from importlib.util import find_spec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from .advanced_features import pipeline, CatBoostAdapter

def candidates(jobs, seed=42, quick=False):
    specs=[]; unavailable=[]
    def add(name,family,model,eng=True,scale=False,native=False,settings=None):
        specs.append(dict(name=name,family=family,estimator=pipeline(model,eng,scale,native),engineered=eng,settings=settings or {}))
    for i,(eng,c,w) in enumerate([(False,1,None),(True,.2,None),(True,1,None),(True,.5,'balanced')]):
        add(f'lr_{i}','logistic',LogisticRegression(C=c,class_weight=w,max_iter=1800,random_state=seed),eng,True,settings=dict(C=c,class_weight=w))
    for i,(eng,depth,leaf,w) in enumerate([(False,12,10,None),(True,12,10,None),(True,18,5,None),(True,12,8,'balanced_subsample')]):
        add(f'rf_{i}','random_forest',RandomForestClassifier(n_estimators=400 if not quick else 12,max_depth=depth,min_samples_leaf=leaf,max_features=.55,class_weight=w,n_jobs=jobs,random_state=seed),eng,settings=dict(depth=depth,leaf=leaf,weight=w))
    for i,(depth,leaf) in enumerate([(12,8),(22,6)]):
        add(f'extra_{i}','extra_trees',ExtraTreesClassifier(n_estimators=450 if not quick else 12,max_depth=depth,min_samples_leaf=leaf,max_features=.7,n_jobs=jobs,random_state=seed),settings=dict(depth=depth,leaf=leaf))
    for i,(eng,leaves,lr,l2) in enumerate([(False,15,.06,2),(True,15,.06,2),(True,31,.035,5),(True,7,.07,2)]):
        add(f'hist_{i}','hist_gradient',HistGradientBoostingClassifier(max_iter=450 if not quick else 12,max_leaf_nodes=leaves,learning_rate=lr,l2_regularization=l2,min_samples_leaf=30,early_stopping=False,random_state=seed),eng,settings=dict(leaves=leaves,lr=lr,l2=l2))
    if find_spec('catboost'):
        for i,(eng,depth,it,lr,l2,w) in enumerate([(False,5,800,.04,6,1),(True,5,800,.04,6,1),(True,6,800,.035,8,1),(True,5,1000,.035,8,2),(True,7,700,.035,10,1),(True,4,700,.05,10,3),(True,4,1000,.035,5,1)]):
            pars=dict(iterations=it if not quick else 12,depth=depth,learning_rate=lr,l2_leaf_reg=l2,scale_pos_weight=w,loss_function='Logloss',random_seed=seed,thread_count=jobs,verbose=False,allow_writing_files=False)
            add(f'cat_{i}','catboost',CatBoostAdapter(pars),eng,native=True,settings=pars)
    else: unavailable.append('catboost')
    if find_spec('lightgbm'):
        from lightgbm import LGBMClassifier
        for i,(eng,leaves,depth,it,lr,reg,w) in enumerate([(False,15,5,600,.04,3,1),(True,15,5,600,.04,3,1),(True,31,7,600,.035,7,1),(True,7,4,800,.035,3,2),(True,15,5,650,.04,8,3),(True,15,5,700,.035,5,1)]):
            pars=dict(n_estimators=it if not quick else 12,num_leaves=leaves,max_depth=depth,learning_rate=lr,reg_lambda=reg,scale_pos_weight=w,min_child_samples=40,subsample=.85,subsample_freq=1,colsample_bytree=.85,n_jobs=jobs,random_state=seed,verbosity=-1)
            add(f'lgb_{i}','lightgbm',LGBMClassifier(**pars),eng,settings=pars)
    else: unavailable.append('lightgbm')
    if find_spec('xgboost'):
        from xgboost import XGBClassifier
        for i,(eng,depth,it,lr,child,l2,w) in enumerate([(False,4,600,.04,8,5,1),(True,4,600,.04,8,5,1),(True,5,650,.035,12,8,1),(True,4,650,.035,15,8,2),(True,3,800,.035,10,5,3)]):
            pars=dict(n_estimators=it if not quick else 12,max_depth=depth,learning_rate=lr,min_child_weight=child,reg_lambda=l2,scale_pos_weight=w,subsample=.85,colsample_bytree=.85,tree_method='hist',eval_metric='logloss',n_jobs=jobs,random_state=seed,verbosity=0)
            add(f'xgb_{i}','xgboost',XGBClassifier(**pars),eng,settings=pars)
    else: unavailable.append('xgboost')
    if quick:
        # Cover all installed model families and both feature variants where available.
        seen=set(); reduced=[]
        for s in specs:
            key=(s['family'],s['engineered'])
            if key not in seen: reduced.append(s); seen.add(key)
        specs=reduced
    return specs,unavailable

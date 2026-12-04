import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from src.config import FEATURES
from src.advanced_features import FeatureBuilder,pipeline,BlendedEstimator
from src.advanced_train import oof_predict,scores,search_blends,calibrate

class TestAdvanced(unittest.TestCase):
    def setUp(self):
        self.X=pd.DataFrame([dict(age=20+i,balance=(-1)**i*100*i,pdays=-1 if i%3 else 10,previous=i%5,job='student' if i%2 else 'retired',marital='single',education='secondary',default='no',housing='no',loan='yes',poutcome='unknown') for i in range(24)])
        self.y=np.array([i%2 for i in range(24)])
    def test_no_leakage_features(self):
        x=self.X.assign(duration=100000,y=self.y,campaign=4,contact='phone',day=3,month='may')
        a=FeatureBuilder(True).fit_transform(x)
        b=FeatureBuilder(True).transform(self.X)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(len(a.columns),26)
        self.assertEqual(a.loc[0,'loan_count'],1)
        self.assertEqual(a.loc[1,'negative_balance'],1)
    def test_oof_and_unseen_category(self):
        m=pipeline(LogisticRegression(max_iter=300),True,True)
        cv=list(StratifiedKFold(3,shuffle=True,random_state=42).split(self.X,self.y))
        p=oof_predict(m,self.X,self.y,cv,1); self.assertTrue(np.isfinite(p).all())
        m.fit(self.X,self.y); unseen=self.X.iloc[:1].assign(job='never_seen')
        self.assertEqual(m.predict_proba(unseen).shape,(1,2))
    def test_blend_calibration(self):
        m=pipeline(LogisticRegression(max_iter=300),False,True).fit(self.X,self.y)
        p=m.predict_proba(self.X)[:,1]; b=BlendedEstimator([m,m],[.25,.75]); np.testing.assert_allclose(b.predict_proba(self.X)[:,1],p)
        c,pc=calibrate(b,p,self.y); np.testing.assert_allclose(c.predict_proba(self.X)[:,1],pc)
        self.assertGreaterEqual(scores(self.y,pc)['f1'],0)
    def test_blend_search(self):
        p=np.linspace(.05,.95,len(self.y)); q=1-p
        rows=search_blends(self.y,{'a':p,'b':q},[dict(name='a',**scores(self.y,p)),dict(name='b',**scores(self.y,q))])
        self.assertEqual(len(rows),3)
        self.assertTrue(all(abs(sum(r['weights'])-1)<1e-10 for r in rows))

if __name__=='__main__': unittest.main()

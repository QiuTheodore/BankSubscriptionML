import itertools
import unittest
import numpy as np
import pandas as pd
from src.focused import threshold_groups, decision, groups, RawSelector
from sklearn.metrics import f1_score
class FocusedTests(unittest.TestCase):
    def test_threshold_exact(self):
        y=np.array([1,0,1,0,0,1,1,0]); p=np.array([.8,.8,.2,.1,.7,.4,.3,.2]); g=np.array([0,0,0,0,1,1,1,1]); t=threshold_groups(y,p,g)
        actual=f1_score(y,decision(p,g,t)); expected=max(f1_score(y,decision(p,g,t)) for t in itertools.product(*[np.r_[2,p[g==k]] for k in (0,1)])); self.assertAlmostEqual(actual,expected)
    def test_group_missing(self):
        y=np.array([1,0,1]); p=np.array([.9,.4,.3]); g=np.zeros(3,int); t=threshold_groups(y,p,g); self.assertEqual(t[1],2); self.assertEqual(len(decision(p,g,t)),3)
    def test_raw_selection(self):
        x=pd.DataFrame({'poutcome':['unknown','success'],'age':[30,40],'duration':[100,200]}); self.assertEqual(groups(x).tolist(),[0,1]); self.assertEqual(RawSelector(['age']).fit_transform(x).columns.tolist(),['age'])
if __name__=='__main__': unittest.main()

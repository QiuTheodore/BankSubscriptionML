import unittest
from io import BytesIO
from zipfile import ZipFile
import pandas as pd
import numpy as np
from src.config import FEATURES
from src.download_data import extract_bank
from src.preprocess_data import clean_frame, preprocess
from src.train_models import threshold_for_f1
from src.statistical_analysis import paired_bootstrap

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.row=dict(age=35,balance=-100,pdays=-1,previous=0,job='student',marital='single',education='unknown',default='no',housing='no',loan='no',poutcome='unknown',duration=999,campaign=3,contact='cellular',day=2,month='may',y='yes')
    def test_pre_campaign(self):
        d=clean_frame(pd.DataFrame([self.row])); self.assertEqual(list(d.columns),FEATURES+['y']); self.assertEqual(d.balance.iloc[0],-100); self.assertEqual(d.pdays.iloc[0],-1); self.assertEqual(d.y.iloc[0],1)
    def test_invalid_label(self):
        with self.assertRaises(ValueError): clean_frame(pd.DataFrame([dict(self.row,y='unknown')]))
    def test_unseen_category(self):
        a=clean_frame(pd.DataFrame([self.row])); b=clean_frame(pd.DataFrame([dict(self.row,job='new occupation')])); p=preprocess(True).fit(a[FEATURES]); self.assertEqual(p.transform(a[FEATURES]).shape,p.transform(b[FEATURES]).shape)
    def test_threshold(self): self.assertGreaterEqual(threshold_for_f1([0,0,1,1],[.1,.2,.3,.4]),.3)
    def test_nested_zip(self):
        inner=BytesIO(); outer=BytesIO()
        with ZipFile(inner,'w') as z: z.writestr('bank/bank-full.csv','a;b\n1;2\n')
        with ZipFile(outer,'w') as z: z.writestr('bank.zip',inner.getvalue())
        self.assertEqual(extract_bank(outer.getvalue()),b'a;b\n1;2\n')
    def test_bootstrap_identical(self):
        p={'prob':np.array([.1,.2,.8,.9]),'threshold':.5}; r=paired_bootstrap([0,0,1,1],{'logistic':p,'selected_optimized':p},repeats=10); self.assertTrue((r.difference==0).all()); self.assertFalse(r.excludes_zero.any())

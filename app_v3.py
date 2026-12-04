import json
import pandas as pd
import streamlit as st
import joblib
from src.config import CATEGORIES, FEATURES
from src.preprocess_data import clean_frame
from src.focused import SAVED, groups, decision
st.title('Bank Subscription Predictor V3')
st.caption('Research prototype. Estimated score is not necessarily a calibrated probability.')
path=SAVED/'records.joblib'
if not path.exists(): st.warning('Train first: python v3.py train'); st.stop()
@st.cache_resource
def load(mtime): return joblib.load(path),json.loads((SAVED/'metadata.json').read_text(encoding='utf-8'))
r,meta=load(path.stat().st_mtime_ns); st.write('Selected:',meta['selected']['name'])
with st.form('customer'):
    age=st.number_input('Age',18,120,35); balance=st.number_input('Average yearly balance (EUR)',value=1000.0); pdays=st.number_input('Days since previous campaign (-1 = not previously contacted)',-1,100000,-1); previous=st.number_input('Previous campaign contacts',0,100000,0); values={k:st.selectbox(k,v) for k,v in CATEGORIES.items()}; ok=st.form_submit_button('Predict')
if ok:
    x=clean_frame(pd.DataFrame([dict(age=age,balance=balance,pdays=pdays,previous=previous,**values)]),False)[FEATURES]; m=r['selected']; p=m['estimator'].predict_proba(x)[:,1]; g=groups(x); h=decision(p,g,m['threshold']); st.metric('Estimated subscription score',f'{p[0]:.1%}'); st.write('Prediction:', 'Yes' if h[0] else 'No'); st.write('History group:', 'Known' if g[0] else 'Unknown'); st.caption('Decision threshold: '+str(m['threshold'][g[0]] if isinstance(m['threshold'],(tuple,list)) else m['threshold']))

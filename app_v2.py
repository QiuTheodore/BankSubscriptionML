import streamlit as st
import pandas as pd
from src.config import CATEGORIES, FEATURES
from src.preprocess_data import clean_frame
from src.advanced_train import ADV_MODELS,load_advanced
st.set_page_config(page_title='Bank Subscription Predictor V2')
st.title('Bank Subscription Predictor V2')
st.caption('Research prototype; score calibration is estimated, not guaranteed in a new population.')
if not (ADV_MODELS/'records.joblib').exists(): st.warning('Train V2 first: python v2.py train'); st.stop()
@st.cache_resource
def models(version): return load_advanced()
records,meta=models((ADV_MODELS/'records.joblib').stat().st_mtime_ns)
if meta['quick_mode']: st.warning('Smoke-test model, not a formal trained model.')
st.write('Selected model:',meta['selected'])
with st.form('customer'):
    age=st.number_input('Age',18,120,35); balance=st.number_input('Average yearly balance (EUR)',value=1000.0); pdays=st.number_input('Days since previous campaign (-1 = never)',-1,100000,-1); previous=st.number_input('Contacts before this campaign',0,100000,0)
    values={k:st.selectbox(k,v) for k,v in CATEGORIES.items()}
    submitted=st.form_submit_button('Predict')
if submitted:
    X=clean_frame(pd.DataFrame([dict(age=age,balance=balance,pdays=pdays,previous=previous,**values)]),False)[FEATURES]
    r=records['selected_optimized']; p=float(r['estimator'].predict_proba(X)[0,1]); st.metric('Estimated subscription probability',f'{p:.1%}'); st.write('Prediction:', 'Yes' if p>=r['threshold'] else 'No'); st.caption(f'Locked decision threshold: {r["threshold"]:.3f}')

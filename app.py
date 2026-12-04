import streamlit as st
import pandas as pd
from src.config import CATEGORIES, MODELS
from src.predict import predict

st.set_page_config(page_title='Bank Subscription Predictor')
st.title('Bank Subscription Predictor')
st.caption('Research prototype — not a production banking decision system.')
if not (MODELS/'selected_optimized.joblib').exists():
    st.warning('Train the model first: python main.py train'); st.stop()
with st.form('customer'):
    age=st.number_input('Age',18,120,35)
    balance=st.number_input('Average yearly balance (EUR)',value=1000.0)
    pdays=st.number_input('Days since previous campaign (-1 = never)',-1,100000, -1)
    previous=st.number_input('Contacts before this campaign',0,100000,0)
    values={k:st.selectbox(k,v) for k,v in CATEGORIES.items()}
    submitted=st.form_submit_button('Predict')
if submitted:
    result=predict(pd.DataFrame([dict(age=age,balance=balance,pdays=pdays,previous=previous,**values)])).iloc[0]
    st.metric('Estimated subscription score',f'{result.subscription_score:.1%}')
    st.write('Prediction:','Yes' if result.prediction else 'No')
    st.caption(f'Decision threshold: {result.threshold:.3f}. Model scores are not guaranteed calibrated probabilities.')

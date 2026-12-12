"""Drone Security Analyst — production app.   Run:  streamlit run prod_app.py
(The lab / experiment app is app.py.)"""
import streamlit as st

from prod.common import load_secrets

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛡️", layout="wide")
load_secrets()
st.markdown("""<style>
  [data-testid="stHeader"] {background: transparent;}
  .block-container {padding-top: 1.6rem; max-width: 1200px;}
  div[data-testid="stExpander"] details summary p {font-size: 1.02rem;}
  .hero {font-size: 1.15rem; line-height: 1.5; padding: .9rem 1.1rem; border-radius: .6rem;
         background: rgba(51,140,237,.12); border-left: 4px solid #338ced; margin: .4rem 0 1rem 0;}
</style>""", unsafe_allow_html=True)

st.navigation([
    st.Page("prod/analyze.py", title="Analyze", icon="🛡️", default=True),
    st.Page("prod/evaluation.py", title="Evaluation", icon="📏"),
    st.Page("prod/retrieval_analyst.py", title="Retrieval Analyst", icon="🔎"),
], position="top").run()

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmenting synthetic phantoms", layout="wide")
st.caption("EXPERIMENT  /  05     •     MEDVISION-SEGMENTATION")
st.title("Segmenting synthetic phantoms")
df = pd.read_csv("scores.csv")
st.caption("Synthetic training demonstration only. Never use for clinical decisions.")
st.image("comparison.png")
metric = st.selectbox("Metric", list(df.columns[2:]), index=0)
st.line_chart(df.pivot(index="sample", columns="model", values=metric))
st.dataframe(df.groupby("model")[metric].describe())

from inference import show

show()

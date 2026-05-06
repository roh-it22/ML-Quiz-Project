import streamlit as st
import pandas as pd

def run():

    st.header("📂 Upload Dataset")

    file = st.file_uploader("Upload CSV")

    if file:
        df = pd.read_csv(file)
        st.session_state["df"] = df

        st.success("Dataset Loaded")
        st.dataframe(df.head())
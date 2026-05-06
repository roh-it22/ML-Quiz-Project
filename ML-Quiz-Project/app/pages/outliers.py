import streamlit as st
import numpy as np

def detect_outliers(df, col):

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    return outliers, lower, upper


def run():

    st.header("🚨 Outlier Detection")

    df = st.session_state.get("df")

    if df is None:
        return

    col = st.selectbox("Column", df.columns)

    if st.button("Detect"):

        outliers, lower, upper = detect_outliers(df, col)

        st.write("Lower:", lower)
        st.write("Upper:", upper)
        st.write("Outliers:", len(outliers))

        st.dataframe(outliers)

    action = st.selectbox("Handle Outliers", ["None", "Remove", "Cap"])

    if st.button("Apply"):

        if action == "Remove":

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            df = df[(df[col] >= Q1-1.5*IQR) & (df[col] <= Q3+1.5*IQR)]

        elif action == "Cap":

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5*IQR
            upper = Q3 + 1.5*IQR

            df[col] = np.clip(df[col], lower, upper)

        st.session_state["df"] = df
        st.success("Applied")
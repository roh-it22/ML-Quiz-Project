import streamlit as st
import pandas as pd


def run():
    st.header("🧹 Preprocessing")

    df = st.session_state.get("df")

    if df is None:
        st.warning("Upload dataset first")
        return

    df = df.copy()
    null_counts = df.isnull().sum()
    cols = null_counts[null_counts > 0].index.tolist()

    if len(cols) == 0:
        st.success("No missing values found 🎉")
        return

    st.subheader("Missing Value Handling")
    strategies = {}

    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            options = ["mean", "median", "mode", "drop"]
            default = "mean"
        else:
            options = ["mode", "drop"]
            default = "mode"

        strategies[c] = st.selectbox(
            f"{c} ({df[c].dtype})", options, index=options.index(default)
        )

    if st.button("Apply Preprocessing"):
        for c, m in strategies.items():
            if m == "drop":
                df = df.drop(columns=[c])
            elif m == "mean" and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].mean())
            elif m == "median" and pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].median())
            elif m == "mode":
                if not df[c].mode().empty:
                    df[c] = df[c].fillna(df[c].mode()[0])
                else:
                    df[c] = df[c].fillna("Unknown")

        st.session_state["df"] = df
        st.success("✅ Preprocessing Complete!")
        st.rerun()
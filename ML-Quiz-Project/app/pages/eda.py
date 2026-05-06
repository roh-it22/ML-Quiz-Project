import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

def run():

    st.header("📊 Exploratory Data Analysis")

    df = st.session_state.get("df")

    if df is None:
        st.warning("Upload dataset first")
        return

    col = st.selectbox("Select Column", df.columns)

    # detect type
    if df[col].dtype == "object":

        st.subheader("Categorical Distribution")

        fig, ax = plt.subplots()
        df[col].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Category Count")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    else:

        st.subheader("Numerical Distribution")

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))

        sns.histplot(df[col], ax=ax[0])
        ax[0].set_title("Histogram")

        sns.boxplot(y=df[col], ax=ax[1])
        ax[1].set_title("Boxplot")

        st.pyplot(fig)
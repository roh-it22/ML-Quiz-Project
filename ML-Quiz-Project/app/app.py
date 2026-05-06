import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(page_title="ML SaaS Studio", layout="wide")

# 🔥 REMOVE DEFAULT MULTIPAGE MENU
st.markdown("""
<style>
[data-testid="stSidebarNav"] {display: none;}
</style>
""", unsafe_allow_html=True)

st.title("ML SaaS Studio")

# =========================================================
# PAGE FLOW
# =========================================================
pages = [
    "Upload",
    "Preprocess",
    "EDA",
    "Outliers",
    "Split",   # ✅ ADDED
    "Feature Selection",
    "Model",
    "Results"
]

# =========================================================
# SESSION STATE INIT
# =========================================================
if "page_index" not in st.session_state:
    st.session_state.page_index = 0

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
selected_page = st.sidebar.radio(
    "Navigation",
    pages,
    index=st.session_state.page_index
)

st.session_state.page_index = pages.index(selected_page)
page = pages[st.session_state.page_index]

# =========================================================
# PAGE ROUTING
# =========================================================
if page == "Upload":
    from pages.upload import run
    run()

elif page == "Preprocess":
    from pages.preprocess import run
    run()

elif page == "EDA":
    from pages.eda import run
    run()

elif page == "Outliers":
    from pages.outliers import run
    run()

elif page == "Split":
    from pages.split import run
    run()

elif page == "Feature Selection":
    from pages.ga import run
    run()

elif page == "Model":
    from pages.model import run
    run()

elif page == "Results":
    from pages.results import run
    run()

# =========================================================
# NAVIGATION BUTTONS
# =========================================================
st.markdown("---")

col1, col2, col3 = st.columns([1, 2, 1])

# ---------------- PREVIOUS ----------------
with col1:
    if st.session_state.page_index > 0:
        if st.button("⬅ Previous"):
            st.session_state.page_index -= 1
            st.rerun()

# ---------------- NEXT / DOWNLOAD ----------------
with col3:

    is_last = st.session_state.page_index == len(pages) - 1

    if is_last:
        # ✅ FINAL DOWNLOAD
        if "results_df" in st.session_state:
            st.download_button(
                "⬇ Download Results",
                data=st.session_state["results_df"].to_csv(index=False),
                file_name="results.csv",
                mime="text/csv"
            )
        else:
            st.info("Run Results page first")

    else:
        # =====================================================
        # FLOW VALIDATION (FIXED)
        # =====================================================
        allow_next = True

        # Upload must be done
        if page == "Upload" and "df" not in st.session_state:
            allow_next = False

        # Split must be applied before Model
        if page == "Split" and "Xtr" not in st.session_state:
            allow_next = False

        # Model must be trained before Results
        if page == "Model" and "model_results" not in st.session_state:
            allow_next = False

        # GA is optional → no blocking

        # =====================================================
        # BUTTON
        # =====================================================
        if st.button("Next ➡", disabled=not allow_next):
            st.session_state.page_index += 1
            st.rerun()
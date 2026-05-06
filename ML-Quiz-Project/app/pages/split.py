import streamlit as st
from sklearn.model_selection import train_test_split

def run():

    st.header("✂️ Train-Test Split")

    df = st.session_state.get("df")

    if df is None:
        st.warning("Upload dataset first")
        return

    # ---------------- TARGET ----------------
    target = st.selectbox(
        "Select Target Column",
        df.columns,
        index=df.columns.get_loc(
            st.session_state.get("target", df.columns[0])
        )
    )

    # store target globally
    st.session_state["target"] = target

    X = df.drop(columns=[target])
    y = df[target]

    # ---------------- SPLIT SETTINGS ----------------
    st.subheader("📊 Split Settings")

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider("Test Size", 0.1, 0.5, 0.2)

    with col2:
        random_state = st.number_input("Random State", value=42)

    # ---------------- APPLY ----------------
    if st.button("Apply Split"):

        Xtr, Xte, ytr, yte = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )

        # =====================================================
        # 🔥 GLOBAL STORAGE (VERY IMPORTANT)
        # =====================================================

        st.session_state["split"] = {
            "test_size": test_size,
            "random_state": random_state,
            "target": target
        }

        # store actual split data
        st.session_state["Xtr"] = Xtr
        st.session_state["Xte"] = Xte
        st.session_state["ytr"] = ytr
        st.session_state["yte"] = yte

        # store feature names (for GA + Results)
        st.session_state["feature_names"] = list(X.columns)

        # flag
        st.session_state["split_done"] = True

        # =====================================================
        # UI
        # =====================================================
        st.success("✅ Split applied globally!")

        st.write("📌 Target:", target)
        st.write("📊 Train shape:", Xtr.shape)
        st.write("📊 Test shape:", Xte.shape)

    # =====================================================
    # INFO IF ALREADY SPLIT
    # =====================================================
    if st.session_state.get("split_done"):

        st.info("ℹ️ Split already created and will be reused everywhere.")

        split = st.session_state["split"]

        st.write("Test Size:", split["test_size"])
        st.write("Random State:", split["random_state"])
        st.write("Target:", split["target"])
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import accuracy_score, r2_score
from sklearn.base import clone

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =========================================================
# PREPROCESSOR
# =========================================================
def build_preprocessor(X):

    cat_cols = X.select_dtypes(include=["object"]).columns
    num_cols = X.select_dtypes(exclude=["object"]).columns

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])


# =========================================================
# MODEL FACTORY
# =========================================================
def get_model(task, name, params):

    params = params or {}

    def safe_params(allowed):
        return {k: v for k, v in params.items() if k in allowed}

    if task == "classification":

        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC

        models = {
            "Logistic Regression": LogisticRegression(**safe_params(["C", "max_iter"])),
            "Decision Tree": DecisionTreeClassifier(**safe_params(["max_depth"])),
            "Random Forest": RandomForestClassifier(**safe_params(["n_estimators", "max_depth"])),
            "SVM": SVC(probability=True, **safe_params(["C"]))
        }

    else:

        from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PolynomialFeatures

        models = {
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(**safe_params(["alpha"])),
            "Lasso": Lasso(**safe_params(["alpha"])),
            "ElasticNet": ElasticNet(**safe_params(["alpha"])),
            "Decision Tree": DecisionTreeRegressor(**safe_params(["max_depth"])),
            "Random Forest": RandomForestRegressor(**safe_params(["n_estimators", "max_depth"])),

            "Polynomial Regression": Pipeline([
                ("poly", PolynomialFeatures(degree=2)),
                ("model", LinearRegression())
            ])
        }

    return models[name]


# =========================================================
# MAIN
# =========================================================
def run():

    st.header("📊 GA vs No-GA Model Comparison")

    df = st.session_state.get("df")
    ga_features = st.session_state.get("ga_features", [])
    ga_history = st.session_state.get("ga_history")

    Xtr = st.session_state.get("Xtr")
    Xte = st.session_state.get("Xte")
    ytr = st.session_state.get("ytr")
    yte = st.session_state.get("yte")

    params = st.session_state.get("params", {})

    if df is None:
        st.warning("Upload dataset first")
        return

    if Xtr is None:
        st.warning("Please perform Train-Test Split first")
        return

    # 🔥 SAFE TARGET
    target = st.session_state.get("target")

    if target is None:
        st.warning("Target not set. Please redo Split step.")
        return

    task = st.session_state.get("task", "classification")

    # ---------------- MODELS ----------------
    if task == "classification":
        model_list = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ]
    else:
        model_list = [
        "Linear Regression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "Polynomial Regression",
        "Decision Tree",
        "Random Forest"
    ]

    selected_models = st.multiselect("Select Models", model_list)

    if not selected_models:
        st.info("Select at least one model")
        return

    # ---------------- SAFE GA FEATURES ----------------
    valid_ga_features = [f for f in ga_features if f in Xtr.columns]

    if ga_features and not valid_ga_features:
        st.warning("GA features mismatch with dataset → ignored")

    # ---------------- STORAGE ----------------
    scores_no_ga = []
    scores_ga = []
    results_rows = []

    # =========================================================
    # MODEL LOOP
    # =========================================================
    for name in selected_models:

        model = get_model(task, name, params)

        # -------- NO GA --------
        pipe_no_ga = Pipeline([
            ("prep", build_preprocessor(Xtr)),
            ("model", clone(model))
        ])

        pipe_no_ga.fit(Xtr, ytr)
        pred_no_ga = pipe_no_ga.predict(Xte)

        score_no_ga = (
            accuracy_score(yte, pred_no_ga)
            if task == "classification"
            else r2_score(yte, pred_no_ga)
        )

        scores_no_ga.append(score_no_ga)

        # -------- WITH GA --------
        if valid_ga_features:

            Xtr_g = Xtr[valid_ga_features]
            Xte_g = Xte[valid_ga_features]

            pipe_ga = Pipeline([
                ("prep", build_preprocessor(Xtr_g)),
                ("model", clone(model))
            ])

            pipe_ga.fit(Xtr_g, ytr)
            pred_ga = pipe_ga.predict(Xte_g)

            score_ga = (
                accuracy_score(yte, pred_ga)
                if task == "classification"
                else r2_score(yte, pred_ga)
            )
        else:
            pred_ga = [None] * len(pred_no_ga)
            score_ga = None

        scores_ga.append(score_ga)

        # -------- SAVE ROWS --------
        for i in range(len(yte)):
            results_rows.append({
                "Model": name,
                "Actual": yte.iloc[i],
                "Pred_No_GA": pred_no_ga[i],
                "Pred_GA": pred_ga[i] if valid_ga_features else None
            })

    # =========================================================
    # 📊 BAR GRAPH
    # =========================================================
    st.subheader("📊 Model Performance")

    x = np.arange(len(selected_models))
    fig, ax = plt.subplots()

    ax.bar(x - 0.2, scores_no_ga, width=0.4, label="No GA")

    if valid_ga_features:
        ax.bar(x + 0.2, scores_ga, width=0.4, label="With GA")

    ax.set_xticks(x)
    ax.set_xticklabels(selected_models, rotation=20)
    ax.set_ylabel("Score")
    ax.set_title("GA vs No-GA")
    ax.legend()

    st.pyplot(fig)

    # =========================================================
    # 📈 GA CONVERGENCE
    # =========================================================
    if ga_history:
        st.subheader("📈 GA Convergence")

        fig2, ax2 = plt.subplots()
        ax2.plot(ga_history, marker="o")
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Fitness")

        st.pyplot(fig2)

    # =========================================================
    # 📊 TABLE
    # =========================================================
    results_df = pd.DataFrame(results_rows)

    st.subheader("📋 Actual vs Predicted")
    st.dataframe(results_df.head(50))

    # =========================================================
    # 📊 VISUALS
    # =========================================================
    if task == "regression":

        st.subheader("📊 Regression Scatter")

        fig3, ax3 = plt.subplots()

        ax3.scatter(results_df["Actual"], results_df["Pred_No_GA"], label="No GA")

        if valid_ga_features:
            ax3.scatter(results_df["Actual"], results_df["Pred_GA"], label="With GA")

        ax3.set_xlabel("Actual")
        ax3.set_ylabel("Predicted")
        ax3.legend()

        st.pyplot(fig3)

    else:
        st.subheader("📊 Prediction Distribution")

        fig4, ax4 = plt.subplots()

        pd.Series(results_df["Pred_No_GA"]).value_counts().plot(kind="bar", ax=ax4, alpha=0.6, label="No GA")

        if valid_ga_features:
            pd.Series(results_df["Pred_GA"]).value_counts().plot(kind="bar", ax=ax4, alpha=0.6, label="With GA")

        ax4.legend()
        st.pyplot(fig4)

    # =========================================================
    # SAVE
    # =========================================================
    st.session_state["results_df"] = results_df

    st.success("Results ready for download ✅")
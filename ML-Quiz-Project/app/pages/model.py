import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score, r2_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures


# =========================================================
# PREPROCESSOR
# =========================================================
def build_preprocessor(X):
    cat_cols = []
    num_cols = []

    for i in range(X.shape[1]):
        if isinstance(X.iloc[0, i], str):
            cat_cols.append(i)
        else:
            num_cols.append(i)

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])


# =========================================================
# MODEL FACTORY
# =========================================================
def get_model(task, model_name, params):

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

    return models[model_name]


# =========================================================
# MAIN
# =========================================================
def run():

    st.header("🤖 Model Training")

    df = st.session_state.get("df")

    if df is None:
        st.warning("Upload dataset first")
        return

    # ---------------- CHECK SPLIT ----------------
    if not st.session_state.get("split_done"):
        st.warning("Go to Split page and apply split first")
        return

    # 🔥 LOCK TARGET FROM SPLIT PAGE
    target = st.session_state["split"]["target"]
    st.info(f"🎯 Target Column (locked): {target}")

    # ---------------- TASK ----------------
    task = st.session_state.get("task", "classification")

    task = st.selectbox(
        "Select Task",
        ["classification", "regression"],
        index=0 if task == "classification" else 1
    )

    st.session_state["task"] = task

    # ---------------- MODELS ----------------
    if task == "classification":
        model_list = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"]
    else:
        model_list = [
            "Linear Regression", "Ridge", "Lasso", "ElasticNet",
            "Polynomial Regression", "Decision Tree", "Random Forest"
        ]

    model_name = st.selectbox("Select Model", model_list, key=f"model_{task}")

    # ---------------- HYPERPARAMETERS ----------------
    st.subheader("⚙️ Hyperparameter Tuning")

    params = {}

    if model_name == "Logistic Regression":
        params["C"] = st.number_input("C", 0.01, 10.0, 1.0)
        params["max_iter"] = st.number_input("Max Iterations", 100, 2000, 1000)

    elif model_name == "Decision Tree":
        params["max_depth"] = st.number_input("Max Depth", 1, 50, 5)

    elif model_name == "Random Forest":
        params["n_estimators"] = st.number_input("Number of Trees", 10, 300, 100)
        params["max_depth"] = st.number_input("Max Depth", 1, 50, 5)

    elif model_name in ["Ridge", "Lasso", "ElasticNet"]:
        params["alpha"] = st.number_input("Alpha", 0.001, 10.0, 1.0)

    elif model_name == "SVM":
        params["C"] = st.number_input("C", 0.01, 100.0, 1.0)

    # ---------------- FEATURES ----------------
    use_ga = st.checkbox("Use GA Features")

    if use_ga and st.session_state.get("ga_features"):
        features = st.session_state["ga_features"]
    else:
        features = [c for c in df.columns if c != target]

    # ---------------- USE SAVED SPLIT ----------------
    Xtr = st.session_state["Xtr"][features]
    Xte = st.session_state["Xte"][features]
    ytr = st.session_state["ytr"]
    yte = st.session_state["yte"]

    # ---------------- MODEL ----------------
    model = get_model(task, model_name, params)

    pipeline = Pipeline([
        ("prep", build_preprocessor(Xtr)),
        ("model", model)
    ])

    # =========================================================
    # TRAIN
    # =========================================================
    if st.button("🚀 Train Model"):

        pipeline.fit(Xtr, ytr)
        pred = pipeline.predict(Xte)

        # ---------------- CLASSIFICATION ----------------
        if task == "classification":

            acc = accuracy_score(yte, pred)
            f1 = f1_score(yte, pred, average="weighted")

            st.success(f"Accuracy: {round(acc, 4)}")
            st.info(f"F1 Score: {round(f1, 4)}")

            st.subheader("📊 Confusion Matrix")
            cm = confusion_matrix(yte, pred)

            fig_cm, ax_cm = plt.subplots()
            ConfusionMatrixDisplay(cm).plot(ax=ax_cm)
            st.pyplot(fig_cm)

            if len(np.unique(yte)) == 2:
                st.subheader("📉 ROC Curve")

                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                yte_encoded = le.fit_transform(yte)

                if hasattr(pipeline.named_steps["model"], "predict_proba"):
                    probs = pipeline.predict_proba(Xte)[:, 1]
                else:
                    probs = pipeline.decision_function(Xte)

                fpr, tpr, _ = roc_curve(yte_encoded, probs)
                roc_auc = auc(fpr, tpr)

                fig_roc, ax_roc = plt.subplots()
                ax_roc.plot(fpr, tpr, label=f"AUC = {round(roc_auc, 3)}")
                ax_roc.plot([0, 1], [0, 1], linestyle="--")
                ax_roc.legend()

                st.pyplot(fig_roc)

        # ---------------- REGRESSION ----------------
        else:

            r2 = r2_score(yte, pred)
            st.success(f"R2 Score: {round(r2, 4)}")

            fig, ax = plt.subplots()
            ax.scatter(yte, pred)

            z = np.polyfit(yte, pred, 1)
            p = np.poly1d(z)

            ax.plot(yte, p(yte))
            st.pyplot(fig)

        # ---------------- SAVE ----------------
        results_df = pd.DataFrame({
            "Actual": yte,
            "Predicted": pred
        })

        st.session_state["results_df"] = results_df
        st.session_state["model_trained"] = True

        st.subheader("📋 Predictions")
        st.dataframe(results_df.head(50))
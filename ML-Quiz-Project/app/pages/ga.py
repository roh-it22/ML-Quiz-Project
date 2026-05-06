import streamlit as st
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.linear_model import (
    LogisticRegression, LinearRegression,
    Lasso, Ridge, ElasticNet
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import PolynomialFeatures

from ga.ga_engine import run_ga


# =========================================================
# MODEL FACTORY
# =========================================================
def get_model(task, name):

    if task == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier(),
            "KNN": KNeighborsClassifier()
        }

    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(),
            "Random Forest": RandomForestRegressor(),

            "Ridge": Ridge(),
            "Lasso": Lasso(),
            "ElasticNet": ElasticNet(),

            "Polynomial Regression": Pipeline([
                ("poly", PolynomialFeatures(degree=2)),
                ("lr", LinearRegression())
            ]),

            "KNN Regressor": KNeighborsRegressor()
        }

    return models[name]


# =========================================================
# UI
# =========================================================
def run():

    st.header("🧬 Genetic Algorithm Feature Selection")

    df = st.session_state.get("df")

    if df is None:
        st.warning("Upload dataset first")
        return

    # 🔥 USE GLOBAL TASK (IMPORTANT)
    task = st.session_state.get("task", "classification")

    task = st.selectbox(
        "Task",
        ["classification", "regression"],
        index=0 if task == "classification" else 1
    )

    st.session_state["task"] = task

    # objective
    objective = st.selectbox(
        "Objective",
        ["accuracy", "f1", "precision", "recall", "error_rate", "loss"]
        if task == "classification"
        else ["r2", "mae", "rmse", "loss"]
    )

    target = st.selectbox("Target Column", df.columns)

    # ---------------- MODELS ----------------
    if task == "classification":
        model_list = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "KNN"
        ]
    else:
        model_list = [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
            "Ridge",
            "Lasso",
            "ElasticNet",
            "Polynomial Regression",
            "KNN Regressor"
        ]

    model_name = st.selectbox("Model", model_list)
    model = get_model(task, model_name)

    # ---------------- GA SETTINGS ----------------
    st.subheader("⚙️ GA Settings")

    col1, col2 = st.columns(2)

    with col1:
        population_size = st.slider("Population Size", 5, 100, 10)
        generations = st.slider("Generations", 5, 100, 20)

    with col2:
        mutation_rate = st.slider("Mutation Probability", 0.01, 0.5, 0.1)
        crossover_rate = st.slider("Crossover Probability", 0.1, 1.0, 0.8)

    # ---------------- DATA ----------------
    X = df.drop(columns=[target])
    y = df[target]
    names = X.columns

    # 🔥 GET SPLIT FROM SESSION (CRITICAL FIX)
    Xtr = st.session_state.get("Xtr")
    Xte = st.session_state.get("Xte")
    ytr = st.session_state.get("ytr")
    yte = st.session_state.get("yte")

    if Xtr is None:
        st.warning("⚠️ Please go to Split page and apply split first")
        return

    # ---------------- RUN ----------------
    if st.button("Run Genetic Algorithm"):

        with st.spinner("Running Genetic Algorithm..."):

            best, score, history = run_ga(
                model,
                X, y,
                names,
                task,
                objective,
                population_size,
                generations,
                mutation_rate,
                crossover_rate,
                Xtr=Xtr,
                Xte=Xte,
                ytr=ytr,
                yte=yte
            )

        if best is None:
            st.error("GA failed")
            return

        selected_features = [
            names[i] for i in range(len(best)) if best[i] == 1
        ]

        if len(selected_features) == 0:
            st.error("No features selected — try different settings")
            return

        # ---------------- OUTPUT ----------------
        st.success(f"🏆 Best Score: {round(score, 4)}")

        st.write("### Selected Features")
        st.write(selected_features)

        # SAVE FOR OTHER PAGES (IMPORTANT)
        st.session_state["ga_features"] = selected_features
        st.session_state["ga_history"] = history
        st.session_state["task"] = task

        # ---------------- GRAPH ----------------
        fig, ax = plt.subplots()
        ax.plot(history, marker="o")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.set_title("GA Convergence")

        st.pyplot(fig)
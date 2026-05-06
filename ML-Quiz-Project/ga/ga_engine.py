import numpy as np
import random
from concurrent.futures import ThreadPoolExecutor

from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    r2_score, mean_absolute_error
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone


# =========================================================
# POPULATION
# =========================================================
def create_population(size, n_features):
    return [[random.randint(0, 1) for _ in range(n_features)]
            for _ in range(size)]


# =========================================================
# CROSSOVER
# =========================================================
def crossover(p1, p2, rate):
    if random.random() > rate:
        return p1.copy(), p2.copy()

    point = random.randint(1, len(p1) - 1)
    return p1[:point] + p2[point:], p2[:point] + p1[point:]


# =========================================================
# MUTATION
# =========================================================
def mutation(chrom, rate):
    return [
        1 - gene if random.random() < rate else gene
        for gene in chrom
    ]


# =========================================================
# PREPROCESSOR (FIXED)
# =========================================================
def build_preprocessor(X):

    cat_cols = X.select_dtypes(include=["object"]).columns
    num_cols = X.select_dtypes(exclude=["object"]).columns

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])


# =========================================================
# SCORE FUNCTION
# =========================================================
def compute_score(y_true, y_pred, task, objective):

    if task == "classification":

        if objective == "accuracy":
            return accuracy_score(y_true, y_pred)
        elif objective == "f1":
            return f1_score(y_true, y_pred, average="weighted")
        elif objective == "precision":
            return precision_score(y_true, y_pred, average="weighted")
        elif objective == "recall":
            return recall_score(y_true, y_pred, average="weighted")
        elif objective == "error_rate":
            return 1 - accuracy_score(y_true, y_pred)
        elif objective == "loss":
            return -accuracy_score(y_true, y_pred)

    else:

        if objective == "r2":
            return r2_score(y_true, y_pred)
        elif objective == "mae":
            return -mean_absolute_error(y_true, y_pred)
        elif objective == "rmse":
            return -np.sqrt(mean_absolute_error(y_true, y_pred) ** 2)
        elif objective == "loss":
            return -r2_score(y_true, y_pred)

    return -1e9


# =========================================================
# FITNESS CACHE
# =========================================================
fitness_cache = {}


# =========================================================
# FITNESS WORKER (🔥 USE GLOBAL SPLIT)
# =========================================================
def fitness_worker(chrom, Xtr, Xte, ytr, yte, model, task, objective):

    key = tuple(chrom)

    if key in fitness_cache:
        return fitness_cache[key], chrom

    idx = np.where(np.array(chrom) == 1)[0]

    if len(idx) == 0:
        return -1e9, chrom

    # 🔥 use SAME split
    Xtr_sel = Xtr.iloc[:, idx]
    Xte_sel = Xte.iloc[:, idx]

    local_model = clone(model)

    pipeline = Pipeline([
        ("prep", build_preprocessor(Xtr_sel)),
        ("model", local_model)
    ])

    pipeline.fit(Xtr_sel, ytr)
    pred = pipeline.predict(Xte_sel)

    score = compute_score(yte, pred, task, objective)

    # feature penalty
    score -= 0.01 * len(idx)

    fitness_cache[key] = score

    return score, chrom


# =========================================================
# MAIN GA (🔥 UPDATED)
# =========================================================
def run_ga(model, X, y, names,
           task,
           objective,
           population_size,
           generations,
           mutation_rate,
           crossover_rate,
           Xtr=None, Xte=None, ytr=None, yte=None,
           patience=5,
           tolerance=1e-4):

    global fitness_cache
    fitness_cache = {}

    # 🔥 fallback if split not passed
    if Xtr is None:
        from sklearn.model_selection import train_test_split
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    pop = create_population(population_size, len(names))

    best = None
    best_score = -1e9

    history = []
    no_improve = 0

    for gen in range(generations):

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(
                lambda c: fitness_worker(c, Xtr, Xte, ytr, yte, model, task, objective),
                pop
            ))

        prev_best = best_score

        scores = []
        new_pop = []

        for score, chrom in results:
            scores.append(score)
            new_pop.append(chrom)

            if score > best_score:
                best_score = score
                best = chrom.copy()

        history.append(best_score)
        pop = new_pop

        # early stopping
        if abs(best_score - prev_best) < tolerance:
            no_improve += 1
        else:
            no_improve = 0

        if no_improve >= patience:
            break

        # selection
        top_idx = np.argsort(scores)[-max(2, population_size // 2):]
        pop = [pop[i] for i in top_idx]

        # next generation
        next_gen = []

        while len(next_gen) < population_size:
            p1 = random.choice(pop)
            p2 = random.choice(pop)

            c1, c2 = crossover(p1, p2, crossover_rate)

            next_gen.append(mutation(c1, mutation_rate))
            next_gen.append(mutation(c2, mutation_rate))

        pop = next_gen[:population_size]

    return best, best_score, history
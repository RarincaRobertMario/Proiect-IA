"""
ALGORITM EVOLUTIV

Pasi:
    1. Se incarca modelul antrenat de mlp.py (mlp_model.joblib):
       scaler-ul si ponderile (coefs_, intercepts_).
    2. Ponderile MLP devin individul theta_MLP, iar populatia initiala este
       formata din acest individ + variante usor perturbate ale lui.
    3. Algoritmul genetic rafineaza ponderile (fara backpropagation).
    4. Se compara MLP-ul initial cu MLP + EA pe ACELASI set de test.

Rulare:  python mlp.py   (o data)   ->   python evolutionary_mlp.py
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

from mlp import MODEL_PATH, PROJECT_DIR, RANDOM_STATE, TEST_SIZE, load_data

# ---------------------------------------------------------------- configurare
RESULTS_DIR = PROJECT_DIR / "evalg_results"

POP_SIZE = 100            # dimensiunea populatiei
GENERATIONS = 300         # numar de generatii
ELITE_SIZE = 5            # indivizi pastrati direct (include mereu theta_MLP sau mai bun)
TOURNAMENT_SIZE = 3
CROSSOVER_PROB = 0.9
MUTATION_PROB = 0.10      # probabilitate de mutatie per gena
INIT_NOISE = 0.05         # perturbarea initiala in jurul ponderilor MLP
SIGMA_START = 0.05        # mutatie mica: pornim deja de la o solutie buna
SIGMA_END = 0.005


# ----------------------------------------------------------- structura MLP
def mlp_to_theta(mlp):
    """Ponderile sklearn -> vector plat (W1, b1, W2, b2, ...)."""
    parts = []
    for W, b in zip(mlp.coefs_, mlp.intercepts_):
        parts += [W.ravel(), b]
    return np.concatenate(parts)


def unpack(theta, sizes):
    layers, pos = [], 0
    for i in range(len(sizes) - 1):
        n_in, n_out = sizes[i], sizes[i + 1]
        W = theta[pos:pos + n_in * n_out].reshape(n_in, n_out)
        pos += n_in * n_out
        b = theta[pos:pos + n_out]
        pos += n_out
        layers.append((W, b))
    return layers


def forward(theta, X, sizes):
    """ReLU pe straturile ascunse, sigmoid pe iesire (identic cu MLPClassifier)."""
    a = X
    layers = unpack(theta, sizes)
    for W, b in layers[:-1]:
        a = np.maximum(0.0, a @ W + b)
    W, b = layers[-1]
    z = np.clip(a @ W + b, -30, 30)
    return (1.0 / (1.0 + np.exp(-z))).ravel()


def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fitness(theta, X, y, sizes):
    return -bce(y, forward(theta, X, sizes))


# ----------------------------------------------------------- operatori GA
def init_population(theta_mlp, rng):
    """Individul 0 = MLP exact; restul = MLP + zgomot gaussian."""
    pop = theta_mlp + rng.normal(0, INIT_NOISE, (POP_SIZE, theta_mlp.size))
    pop[0] = theta_mlp
    return pop


def tournament(fit, rng):
    idx = rng.integers(0, len(fit), TOURNAMENT_SIZE)
    return idx[np.argmax(fit[idx])]


def crossover(p1, p2, rng):
    if rng.random() > CROSSOVER_PROB:
        return p1.copy()
    alpha = rng.random(p1.shape)
    return alpha * p1 + (1 - alpha) * p2


def mutate(child, sigma, rng):
    mask = rng.random(child.shape) < MUTATION_PROB
    child[mask] += rng.normal(0, sigma, mask.sum())
    return child


def evolve(theta_mlp, X_tr, y_tr, sizes, rng):
    pop = init_population(theta_mlp, rng)
    history = {"best": [], "mean": []}

    for gen in range(GENERATIONS):
        fit = np.array([fitness(ind, X_tr, y_tr, sizes) for ind in pop])
        order = np.argsort(fit)[::-1]
        history["best"].append(-fit[order[0]])
        history["mean"].append(-fit.mean())

        if gen % 10 == 0 or gen == GENERATIONS - 1:
            print(f"Gen {gen:4d} | best train loss {-fit[order[0]]:.4f} "
                  f"| mean {-fit.mean():.4f}")

        sigma = SIGMA_START + (SIGMA_END - SIGMA_START) * gen / GENERATIONS
        new_pop = [pop[i].copy() for i in order[:ELITE_SIZE]]
        while len(new_pop) < POP_SIZE:
            p1 = pop[tournament(fit, rng)]
            p2 = pop[tournament(fit, rng)]
            new_pop.append(mutate(crossover(p1, p2, rng), sigma, rng))
        pop = np.array(new_pop)

    fit = np.array([fitness(ind, X_tr, y_tr, sizes) for ind in pop])
    return pop[np.argmax(fit)], history


# ----------------------------------------------------------- evaluare
def metrics(y_true, prob_stress):
    pred = (prob_stress >= 0.5).astype(int)
    return pred, {
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, pred),
        "F1-score Macro": f1_score(y_true, pred, average="macro"),
        "BCE loss": bce(y_true.values, prob_stress),
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Ruleaza mai intai mlp.py ({MODEL_PATH} lipseste).")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    # 1. model MLP deja antrenat
    saved = joblib.load(MODEL_PATH)
    pipeline = saved["model"]
    feature_columns = saved["feature_columns"]
    scaler = pipeline.named_steps["scaler"]
    mlp = pipeline.named_steps["mlp"]

    sizes = [mlp.coefs_[0].shape[0]] + [W.shape[1] for W in mlp.coefs_]
    theta_mlp = mlp_to_theta(mlp)
    print(f"Arhitectura: {sizes} | lungime individ: {theta_mlp.size}")

    # 2. acelasi split ca in mlp.py (test identic)
    X, y, groups, metadata, _ = load_data()
    tr_idx, te_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE).split(X, y, groups))

    X_tr = scaler.transform(X.iloc[tr_idx][feature_columns])
    X_te = scaler.transform(X.iloc[te_idx][feature_columns])
    y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx]

    # verificare: forward-ul nostru trebuie sa reproduca sklearn
    diff = np.abs(forward(theta_mlp, X_te, sizes)
                  - pipeline.predict_proba(X.iloc[te_idx][feature_columns])[:, 1]).max()
    print(f"Verificare forward vs sklearn (diferenta maxima): {diff:.2e}")

    # 3. evolutie pornind de la MLP
    print("\n========== EVOLUTIE (pornind de la MLP) ==========")
    theta_ea, history = evolve(theta_mlp, X_tr, y_tr, sizes, rng)

    # 4. comparatie pe test
    print("\n========== COMPARATIE PE TEST ==========")
    _, m_mlp = metrics(y_te, forward(theta_mlp, X_te, sizes))
    prob_ea = forward(theta_ea, X_te, sizes)
    pred_ea, m_ea = metrics(y_te, prob_ea)

    comparison = pd.DataFrame({"MLP": m_mlp, "MLP + EA": m_ea})
    comparison["Diferenta"] = comparison["MLP + EA"] - comparison["MLP"]
    print(comparison.round(4))
    comparison.to_csv(RESULTS_DIR / "mlp_vs_evalg_metrics.csv")

    # predictii
    results = metadata.iloc[te_idx].reset_index(drop=True)
    results["Valoare reala"] = y_te.values
    results["Valoare prezisa"] = pred_ea
    results["Probabilitate Stress"] = prob_ea
    results["Probabilitate Baseline"] = 1 - prob_ea
    results["Clasificare corecta"] = results["Valoare reala"] == results["Valoare prezisa"]
    results.to_csv(RESULTS_DIR / "evalg_predictions.csv", index=False)

    # grafice
    plt.figure(figsize=(8, 5))
    plt.plot(history["best"], label="Cel mai bun individ")
    plt.plot(history["mean"], label="Media populatiei")
    plt.axhline(bce(y_tr, forward(theta_mlp, X_tr, sizes)),
                color="gray", linestyle="--", label="MLP initial")
    plt.xlabel("Generatie")
    plt.ylabel("BCE loss (train)")
    plt.title("Rafinarea ponderilor MLP cu algoritmul evolutiv")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "evalg_loss_curve.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred_ea, labels=[0, 1]),
                           display_labels=["Baseline", "Stress"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Matrice de confuzie - MLP + EA")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "evalg_confusion_matrix.png", dpi=300)
    plt.close()

    joblib.dump({"theta": theta_ea, "sizes": sizes, "scaler": scaler,
                 "feature_columns": feature_columns},
                RESULTS_DIR / "evalg_model.joblib")
    print("\nRezultate salvate in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
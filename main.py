import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from MLP.backpropagation_mlp import  RANDOM_STATE, TEST_SIZE, load_data

from MLP.evolutionary_mlp import (
    binary_cross_entropy,
    forward,
    initialize_individual,
    make_layer_sizes,
    parameter_count,
)

PROJECT_DIR = Path(".")
RESULTS_DIR = PROJECT_DIR / "results" / "evolutionary"
DATA_PATH = PROJECT_DIR / "data" / "WESAD_MLP" / "wesad_features.csv"
VALIDATION_SIZE = 0.15

POP_SIZE = 100
GENERATIONS = 500
ELITE_SIZE = 5
TOURNAMENT_SIZE = 3

CROSSOVER_PROB = 0.90
MUTATION_PROB = 0.10
SIGMA_START = 0.05
SIGMA_END = 0.005

def fitness(individual, X_train, y_train, sizes):
    probabilities = forward(individual, X_train, sizes)
    return -binary_cross_entropy(y_train, probabilities)

def initialize_population(sizes, rng):
    return np.vstack([
        initialize_individual(sizes, rng)
        for _ in range(POP_SIZE)
    ])

def tournament_selection(fitness_values, rng):
    candidates = rng.integers(
        0, len(fitness_values), size=TOURNAMENT_SIZE
    )
    return candidates[np.argmax(fitness_values[candidates])]

def crossover(parent1, parent2, rng):
    if rng.random() >= CROSSOVER_PROB:
        return parent1.copy()

    alpha = rng.random(parent1.shape)
    return alpha * parent1 + (1.0 - alpha) * parent2


def mutate(individual, sigma, rng):
    child = individual.copy()
    mask = rng.random(child.shape) < MUTATION_PROB

    if np.any(mask):
        child[mask] += rng.normal(0.0, sigma, size=mask.sum())

    return child


def evolve(X_train, y_train, X_val, y_val, sizes, rng):
    population = initialize_population(sizes, rng)
    history = {
        "best_train_bce": [],
        "mean_train_bce": [],
        "validation_accuracy": [],
    }

    best_ever = None
    best_ever_fitness = -np.inf

    for generation in range(GENERATIONS):
        fitness_values = np.array([
            fitness(ind, X_train, y_train, sizes)
            for ind in population
        ])

        order = np.argsort(fitness_values)[::-1]
        generation_best_fitness = fitness_values[order[0]]

        if generation_best_fitness > best_ever_fitness:
            best_ever_fitness = generation_best_fitness
            best_ever = population[order[0]].copy()

        val_prob = forward(best_ever, X_val, sizes)
        val_pred = (val_prob >= 0.5).astype(int)

        history["best_train_bce"].append(-best_ever_fitness)
        history["mean_train_bce"].append(-float(np.mean(fitness_values)))
        history["validation_accuracy"].append(
            accuracy_score(y_val, val_pred)
        )

        if generation % 10 == 0 or generation == GENERATIONS - 1:
            print(
                f"Generatia {generation:4d} | "
                f"best train BCE {-generation_best_fitness:.6f} | "
                f"mean train BCE {-np.mean(fitness_values):.6f} | "
                f"validation accuracy {history['validation_accuracy'][-1]:.4f}"
            )

        progress = generation / max(GENERATIONS - 1, 1)
        sigma = SIGMA_START + (SIGMA_END - SIGMA_START) * progress

        new_population = [
            population[i].copy()
            for i in order[:ELITE_SIZE]
        ]

        while len(new_population) < POP_SIZE:
            p1_idx = tournament_selection(fitness_values, rng)
            p2_idx = tournament_selection(fitness_values, rng)

            child = crossover(
                population[p1_idx],
                population[p2_idx],
                rng,
            )
            child = mutate(child, sigma, rng)
            new_population.append(child)

        population = np.asarray(new_population)

    final_fitness = np.array([
        fitness(ind, X_train, y_train, sizes)
        for ind in population
    ])
    final_idx = int(np.argmax(final_fitness))

    if final_fitness[final_idx] > best_ever_fitness:
        best_ever = population[final_idx].copy()

    return best_ever, history

def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    values = {
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "F1-score Macro": f1_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "BCE loss": binary_cross_entropy(y_true, probabilities),
    }

    return predictions, values


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    X, y, groups, metadata, feature_columns = load_data(DATA_PATH)

    outer_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_val_idx, test_idx = next(
        outer_splitter.split(X, y, groups)
    )

    inner_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )
    train_local_idx, val_local_idx = next(
        inner_splitter.split(
            X.iloc[train_val_idx],
            y.iloc[train_val_idx],
            groups.iloc[train_val_idx],
        )
    )

    train_idx = train_val_idx[train_local_idx]
    val_idx = train_val_idx[val_local_idx]

    X_train_raw = X.iloc[train_idx][feature_columns]
    X_val_raw = X.iloc[val_idx][feature_columns]
    X_test_raw = X.iloc[test_idx][feature_columns]

    y_train = y.iloc[train_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()
    y_test = y.iloc[test_idx].to_numpy()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    sizes = make_layer_sizes(X_train.shape[1])
    print("\n========== CONFIGURARE MLP + EA ==========")
    print("Arhitectura:", sizes)
    print("Numar ponderi si bias-uri:", parameter_count(sizes))
    print("Exemple train:", len(X_train))
    print("Exemple validation:", len(X_val))
    print("Exemple test:", len(X_test))
    print("Participanti train:", groups.iloc[train_idx].nunique())
    print("Participanti validation:", groups.iloc[val_idx].nunique())
    print("Participanti test:", groups.iloc[test_idx].nunique())

    print("\n========== EVOLUTIE ==========")

    start = time.time()

    best_theta, history = evolve(
        X_train, y_train, X_val, y_val, sizes, rng
    )

    print("\n========== EVALUARE PE TEST ==========")
    train_prob = forward(best_theta, X_train, sizes)
    val_prob = forward(best_theta, X_val, sizes)
    test_prob = forward(best_theta, X_test, sizes)

    end = time.time()
    total_time = end - start

    train_loss = binary_cross_entropy(y_train, train_prob)
    val_loss = binary_cross_entropy(y_val, val_prob)
    predictions, metrics = calculate_metrics(y_test, test_prob)

    print(f"Timp total: {total_time} (s)\n")
    print("Train BCE:", round(train_loss, 6))
    print("Validation BCE:", round(val_loss, 6))
    print("\nMetrici generale pe test:")
    print(pd.Series(metrics).round(4))

    report_dict = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Baseline", "Stress"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Baseline", "Stress"],
        zero_division=0,
    )
    print("\nClassification report pe test:")
    print(report_text)

    pd.DataFrame(
        {"MLP + EA": metrics}
    ).to_csv(
        RESULTS_DIR / "evalg_metrics.csv",
        index=True,
        index_label="Metric",
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        RESULTS_DIR / "evalg_classification_report.csv",
        index=True,
        index_label="Class",
    )

    results = metadata.iloc[test_idx].reset_index(drop=True).copy()
    results["Valoare reala"] = y_test
    results["Valoare prezisa"] = predictions
    results["Probabilitate Stress"] = test_prob
    results["Probabilitate Baseline"] = 1.0 - test_prob
    results["Clasificare corecta"] = (
        results["Valoare reala"] == results["Valoare prezisa"]
    )
    results.to_csv(RESULTS_DIR / "evalg_predictions.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(history["best_train_bce"], label="Cel mai bun BCE train")
    plt.plot(history["mean_train_bce"], label="BCE mediu populatie train")
    plt.xlabel("Generatie")
    plt.ylabel("Binary Cross-Entropy")
    plt.title("Evolutia functiei fitness - MLP Algoritm Evolutiv")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "evalg_loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        np.arange(1, GENERATIONS + 1),
        history["validation_accuracy"],
        label="Validation accuracy",
    )
    plt.xlabel("Generatie")
    plt.ylabel("Accuracy")
    plt.title("Evolutia acuratetii pe setul de validare - MLP Algoritm Evolutiv")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "evalg_validation_accuracy.png",
        dpi=300,
    )
    plt.close()

    pd.DataFrame({
        "Generation": np.arange(1, GENERATIONS + 1),
        "Best train BCE": history["best_train_bce"],
        "Mean train BCE": history["mean_train_bce"],
        "Validation accuracy": history["validation_accuracy"],
    }).to_csv(RESULTS_DIR / "evalg_training_history.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, predictions, labels=[0, 1]),
        display_labels=["Baseline", "Stress"],
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )
    ax.set_title("Matrice de confuzie - MLP Algoritm Evolutiv")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "evalg_confusion_matrix.png", dpi=300)
    plt.close()

    joblib.dump(
        {
            "theta": best_theta,
            "sizes": sizes,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "classes": {0: "Baseline", 1: "Stress"},
        },
        RESULTS_DIR / "evalg_model.joblib",
    )

    print("\nRezultatele MLP + EA au fost salvate in:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()

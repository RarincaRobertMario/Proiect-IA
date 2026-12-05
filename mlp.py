
"""
PERCEPTRON MULTISTRAT (MLP)
Clasificarea stresului folosind caracteristici GSR si PPG.

Clase:
    0 = Baseline
    1 = Stress

Intrari:
    19 caracteristici GSR
    22 caracteristici PPG

subject_id este folosit pentru impartirea datelor,
nu ca intrare in reteaua neuronala.
"""

from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay
)


#configurare
PROJECT_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "WESAD_MLP"
    / "wesad_features.csv"
)

RESULTS_DIR = PROJECT_DIR / "mlp_results"

MODEL_PATH = RESULTS_DIR / "mlp_model.joblib"
PREDICTIONS_PATH = RESULTS_DIR / "mlp_predictions.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20


#1. incarcare date
def load_data():

    print("\n========== INCARCARE DATE ==========")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset-ul nu a fost gasit: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    # Selectam caracteristicile GSR si PPG
    feature_columns = [
        col for col in data.columns
        if col.startswith("gsr_") or col.startswith("ppg_")
    ]

    if "label" not in data.columns:
        raise ValueError("Coloana label lipseste!")

    if "subject_id" not in data.columns:
        raise ValueError("Coloana subject_id lipseste!")

    # Datele de intrare
    X = data[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    y = pd.to_numeric(data["label"], errors="coerce")

    groups = data["subject_id"]

    # Pastram informatiile despre fiecare fereastra
    metadata_columns = [
        col for col in [
            "subject_id",
            "phase",
            "window_start",
            "window_end"
        ]
        if col in data.columns
    ]

    metadata = data[metadata_columns].copy()

    # Eliminam randurile incomplete
    valid = (
        X.notna().all(axis=1)
        & y.notna()
        & groups.notna()
    )

    X = X.loc[valid].reset_index(drop=True).astype(float)
    y = y.loc[valid].reset_index(drop=True).astype(int)
    groups = groups.loc[valid].reset_index(drop=True)
    metadata = metadata.loc[valid].reset_index(drop=True)

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Dataset-ul trebuie sa contina clasele 0 si 1."
        )

    print("Dataset incarcat cu succes!")
    print("Numar exemple:", len(X))
    print("Numar caracteristici:", len(feature_columns))
    print("Numar participanti:", groups.nunique())

    print("\nDistributia claselor:")
    print(y.value_counts().sort_index())

    return X, y, groups, metadata, feature_columns


#impartim train test

def split_data(X, y, groups, metadata):

    print("\n========== IMPARTIRE DATE ==========")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    metadata_test = metadata.iloc[test_idx].reset_index(drop=True)

    train_subjects = groups.iloc[train_idx].unique()
    test_subjects = groups.iloc[test_idx].unique()

    print("Participanti train:", sorted(train_subjects))
    print("Participanti test:", sorted(test_subjects))

    print("Exemple train:", len(X_train))
    print("Exemple test:", len(X_test))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata_test
    )


#3. construire retele neuronale

def create_mlp():

    print("\n========== CONSTRUIRE MLP ==========")

    model = Pipeline([

        # Standardizarea caracteristicilor
        ("scaler", StandardScaler()),

        # Perceptron multistrat
        ("mlp", MLPClassifier(

            hidden_layer_sizes=(64, 32),

            activation="relu",

            solver="adam",

            alpha=0.001,

            learning_rate_init=0.001,

            max_iter=1000,

            early_stopping=True,

            validation_fraction=0.15,

            n_iter_no_change=30,

            random_state=RANDOM_STATE
        ))
    ])

    return model


#4. antrenare retele
def train_model(model, X_train, y_train):

    print("\n========== ANTRENARE MLP ==========")

    model.fit(X_train, y_train)

    mlp = model.named_steps["mlp"]

    print("Antrenare finalizata!")
    print("Numar epoci:", mlp.n_iter_)

    return model


#evaluarea modelului

def evaluate_model(
    model,
    X_test,
    y_test,
    metadata_test,
    feature_columns
):

    print("\n========== EVALUARE MLP ==========")

    # Predictii
    predictions = model.predict(X_test)

    # Probabilitatile pentru fiecare clasa
    probabilities = model.predict_proba(X_test)

    mlp = model.named_steps["mlp"]

    class_0_index = list(mlp.classes_).index(0)
    class_1_index = list(mlp.classes_).index(1)

    prob_baseline = probabilities[:, class_0_index]
    prob_stress = probabilities[:, class_1_index]

    # Metrici
    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("F1-score:", round(f1, 4))

    print("\nRaport de clasificare:")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Baseline", "Stress"],
        zero_division=0
    )

    print(report)

    # Matricea de confuzie
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nMatrice de confuzie:")
    print(matrix)

    # ==================================================
    # SALVAREA PREDICTIILOR CSV
    # ==================================================

    results = metadata_test.copy()

    # Adaugam caracteristicile originale GSR si PPG
    features_test = X_test.reset_index(drop=True)

    results = pd.concat(
        [results, features_test],
        axis=1
    )

    results["Valoare reala"] = y_test.reset_index(drop=True)

    results["Valoare prezisa"] = predictions

    results["Probabilitate Baseline"] = prob_baseline

    results["Probabilitate Stress"] = prob_stress

    results["Incredere predictie"] = probabilities.max(axis=1)

    results["Clasificare corecta"] = (
        results["Valoare reala"]
        == results["Valoare prezisa"]
    )

    results.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\nPredictiile au fost salvate in:")
    print(PREDICTIONS_PATH)

    # ==================================================
    # SALVAREA METRICILOR
    # ==================================================

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Balanced Accuracy",
            "F1-score Macro"
        ],
        "Valoare": [
            accuracy,
            balanced_accuracy,
            f1
        ]
    })

    metrics.to_csv(
        RESULTS_DIR / "mlp_metrics.csv",
        index=False
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Baseline", "Stress"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    return matrix


#6.grafice matrice confuzie

def plot_confusion_matrix(matrix):

    print("\nGenerare matrice de confuzie...")

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Baseline", "Stress"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title("Matrice de confuzie - MLP")

    ax.set_xlabel("Valoare prezisa")
    ax.set_ylabel("Valoare reala")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("Matricea de confuzie a fost salvata!")


#7.grafic loss
def plot_loss(model):

    print("\nGenerare grafic Loss...")

    mlp = model.named_steps["mlp"]

    loss_values = mlp.loss_curve_

    epochs = range(1, len(loss_values) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        loss_values,
        label="Training Loss"
    )

    plt.title("Evolutia erorii in timpul antrenarii")

    plt.xlabel("Epoca")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "loss_curve.png",
        dpi=300
    )

    plt.close()

    print("Graficul Loss a fost salvat!")


#grafic validation accuracy
def plot_validation_accuracy(model):

    print("\nGenerare grafic Validation Accuracy...")

    mlp = model.named_steps["mlp"]

    scores = mlp.validation_scores_

    epochs = range(1, len(scores) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        scores,
        label="Validation Accuracy"
    )

    plt.title("Evolutia acuratetii pe setul de validare")

    plt.xlabel("Epoca")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "validation_accuracy.png",
        dpi=300
    )

    plt.close()

    print("Graficul Validation Accuracy a fost salvat!")


#9.salvare model
def save_model(model, feature_columns):

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "classes": {
                0: "Baseline",
                1: "Stress"
            }
        },
        MODEL_PATH
    )

    print("\nModel salvat in:")
    print(MODEL_PATH)


#main
def main():

    # Cream directorul pentru rezultate
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Incarcare date
    X, y, groups, metadata, feature_columns = load_data()

    # 2. Impartire train/test
    (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata_test
    ) = split_data(
        X,
        y,
        groups,
        metadata
    )

    # 3. Construire retea
    model = create_mlp()

    # 4. Antrenare
    model = train_model(
        model,
        X_train,
        y_train
    )

    # 5. Evaluare
    matrix = evaluate_model(
        model,
        X_test,
        y_test,
        metadata_test,
        feature_columns
    )

    # 6. Generare grafice
    plot_confusion_matrix(matrix)

    plot_loss(model)

    plot_validation_accuracy(model)

    # 7. Salvare model
    save_model(
        model,
        feature_columns
    )

    print("\n====================================")
    print("PROIECT MLP FINALIZAT CU SUCCES!")
    print("====================================")

    print("\nToate rezultatele se gasesc in:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()

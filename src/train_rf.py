import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from preprocessing import load_and_preprocess_data

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data()
os.makedirs("artifacts", exist_ok=True)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1_score": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        cm_path = f"artifacts/cm_rf_trial_{trial.number}.png"
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_val, y_pred, ax=ax_cm, cmap="Greens")
        ax_cm.set_title(f"Matrice de confusion - RF Trial {trial.number}")
        fig_cm.tight_layout()
        fig_cm.savefig(cm_path)
        plt.close(fig_cm)
        mlflow.log_artifact(cm_path)

        roc_path = f"artifacts/roc_rf_trial_{trial.number}.png"
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_val, y_proba, ax=ax_roc)
        ax_roc.set_title(f"Courbe ROC - RF Trial {trial.number}")
        fig_roc.tight_layout()
        fig_roc.savefig(roc_path)
        plt.close(fig_roc)
        mlflow.log_artifact(roc_path)

        time.sleep(0.5)
        return metrics["f1_score"]

if __name__ == "__main__":
    with mlflow.start_run(run_name="study_RandomForest"):
        study = optuna.create_study(direction="maximize", study_name="study_RandomForest")
        study.optimize(objective, n_trials=30)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_f1_score", study.best_value)

        print("Meilleur F1-score (validation) :", study.best_value)
        print("Meilleurs hyperparamètres :", study.best_params)

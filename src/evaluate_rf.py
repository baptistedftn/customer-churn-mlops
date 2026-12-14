import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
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
experiment_name = "Telco_Customer_Churn_Optuna"
mlflow.set_experiment(experiment_name)

# 1. Récupération automatique des meilleurs hyperparamètres depuis study_RandomForest
client = MlflowClient()
experiment = client.get_experiment_by_name(experiment_name)
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.mlflow.runName = 'study_RandomForest' and status = 'FINISHED'",
    order_by=["start_time DESC"],
    max_results=1,
)
best_study_run = runs[0]
raw_params = best_study_run.data.params

best_params = {
    "n_estimators": int(raw_params["best_n_estimators"]),
    "max_depth": None if raw_params["best_max_depth"] == "None" else int(raw_params["best_max_depth"]),
    "min_samples_split": int(raw_params["best_min_samples_split"]),
    "min_samples_leaf": int(raw_params["best_min_samples_leaf"]),
    "max_features": raw_params["best_max_features"],
    "class_weight": None if raw_params["best_class_weight"] == "None" else raw_params["best_class_weight"],
    "random_state": 42,
    "n_jobs": -1,
}

# 2. Chargement des données et fusion de Train + Validation
X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data()
X_train_full = pd.concat([X_train, X_val], axis=0)
y_train_full = pd.concat([y_train, y_val], axis=0)

os.makedirs("artifacts", exist_ok=True)

# 3. Réentraînement final, évaluation sur Test et enregistrement dans le Registry
with mlflow.start_run(run_name="final_RandomForest_Test"):
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train_full, y_train_full)

    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1_score": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
    }

    mlflow.log_params(best_params)
    mlflow.log_metrics(test_metrics)

    model_info = mlflow.sklearn.log_model(
        final_model,
        name="final_rf_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    # Artéfacts finaux sur Test
    cm_path = "artifacts/cm_rf_final_test.png"
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax_cm, cmap="Greens")
    ax_cm.set_title("Matrice de confusion - Final Random Forest (Test)")
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path)
    plt.close(fig_cm)
    mlflow.log_artifact(cm_path)

    roc_path = "artifacts/roc_rf_final_test.png"
    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax_roc)
    ax_roc.set_title("Courbe ROC - Final Random Forest (Test)")
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path)
    plt.close(fig_roc)
    mlflow.log_artifact(roc_path)

    # 4. Enregistrement dans le MLflow Model Registry
    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name="TelcoChurnRandomForest",
    )

    print("\n--- Résultats finaux Random Forest (Test) ---")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"\nModèle enregistré dans le Registry : {registered_model.name} (version {registered_model.version})")

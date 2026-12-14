import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath="data/WA_Fn-UseC_-Telco-Customer-Churn.csv", random_state=42):
    # 1. Chargement des données
    df = pd.read_csv(filepath)

    # 2. Suppression de l'identifiant client inutile
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # 3. Traitement des valeurs manquantes sur TotalCharges (espaces vides -> NaN -> médiane)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # 4. Encodage de la variable cible Churn (Yes -> 1, No -> 0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # 5. Séparation features / cible
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 6. Encodage One-Hot des variables catégorielles
    X = pd.get_dummies(X, drop_first=True)

    # 7. Découpage Train (60%), Validation (20%), Test (20%) stratifié
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=random_state, stratify=y_temp
    )

    # 8. Normalisation des colonnes numériques (fit uniquement sur Train)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    return X_train, X_val, X_test, y_train, y_val, y_test

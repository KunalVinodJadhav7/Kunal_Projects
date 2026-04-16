import os
import json
import joblib
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import xgboost as xgb
import lightgbm as lgb

import plotly.express as px

# CONFIG
DATASET_PATH = r"C:\Users\kphvj\.vscode\Programs\PROJECTS_HAR\datasets\HAR\UCI HAR Dataset\UCI HAR Dataset"
MODELS_DIR = "models"
PLOTS_DIR = "plots"

# LOAD DATASET
def load_dataset():
    train_path = os.path.join(DATASET_PATH, "train")
    test_path = os.path.join(DATASET_PATH, "test")

    # Read features
    features = pd.read_csv(os.path.join(DATASET_PATH, "features.txt"), sep=r"\s+", header=None)

    # Clean feature names and make unique
    raw_feature_names = features[1].tolist()
    clean_feature_names = []
    seen = {}
    for name in raw_feature_names:
        name = name.replace("(", "").replace(")", "").replace("-", "_").replace(",", "_")
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        clean_feature_names.append(name)
    feature_names = clean_feature_names

    # Load train/test datasets
    X_train = pd.read_csv(os.path.join(train_path, "X_train.txt"), sep=r"\s+", header=None)
    y_train = pd.read_csv(os.path.join(train_path, "y_train.txt"), header=None).to_numpy().astype(int).ravel()
    X_test = pd.read_csv(os.path.join(test_path, "X_test.txt"), sep=r"\s+", header=None)
    y_test = pd.read_csv(os.path.join(test_path, "y_test.txt"), header=None).to_numpy().astype(int).ravel()

    # Convert labels 1-6 → 0-5
    y_train = y_train - 1
    y_test = y_test - 1

    # Assign cleaned column names
    X_train.columns = feature_names
    X_test.columns = feature_names

    return X_train, X_test, y_train, y_test, feature_names

# TRAIN MODELS
def train_models():
    print("\nLoading dataset...")
    X_train, X_test, y_train, y_test, feature_names = load_dataset()

    print("Train Shape:", X_train.shape)
    print("Test Shape :", X_test.shape)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Save feature columns
    joblib.dump(feature_names, f"{MODELS_DIR}/feature_columns.pkl")

    # Scaling
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")

    # Models
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200),
        "SVM": SVC(probability=True),
        "DecisionTree": DecisionTreeClassifier(),
        "NaiveBayes": GaussianNB(),
        "LogisticRegression": LogisticRegression(max_iter=500),
        "KNN": KNeighborsClassifier(),

        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            objective="multi:softprob",
            eval_metric="mlogloss"
        ),

        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=10,
            num_leaves=31,
            min_data_in_leaf=20,
            learning_rate=0.05,
            verbosity=-1
        )
    }

    results = []
    results_json = {}
    best_model = None
    best_accuracy = 0
    best_name = ""

    print("\nTraining Models...\n")

    for name, model in models.items():
        print("Training:", name)
        if name == "XGBoost":
            model.fit(X_train.values, y_train)
            preds = model.predict(X_test.values)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="weighted")
        rec = recall_score(y_test, preds, average="weighted")

        joblib.dump(model, f"{MODELS_DIR}/{name}.pkl")
        results.append({"Model": name, "Accuracy": acc})
        results_json[name] = {"accuracy": float(acc), "precision": float(prec), "recall": float(rec)}

        print(f"{name} Accuracy:", acc)

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = name

    # Save best model
    joblib.dump(best_model, f"{MODELS_DIR}/best_model.pkl")
    print("\nBest Model :", best_name)
    print("Best Accuracy :", best_accuracy)

    # Save report
    with open(f"{MODELS_DIR}/model_report.json", "w") as f:
        json.dump(results_json, f, indent=4)

    # Plot comparison
    results_df = pd.DataFrame(results)
    fig = px.bar(results_df, x="Model", y="Accuracy", text="Accuracy", title="Model Accuracy Comparison", color="Accuracy")
    fig.write_html(f"{PLOTS_DIR}/model_accuracy_comparison.html")
    print("Model comparison plot saved.")

    # Feature importance
    print("\nCalculating feature importance...")
    rf = RandomForestClassifier(n_estimators=300)
    rf.fit(X_train, y_train)

    feature_df = pd.DataFrame({"Feature": feature_names, "Importance": rf.feature_importances_}).sort_values(by="Importance", ascending=False)
    top_features = feature_df.head(15)
    top_features.to_csv("top_features.csv", index=False)

    print("\nTop Features:\n", top_features)

    with open(f"{MODELS_DIR}/dominant_features.json", "w") as f:
        json.dump(top_features["Feature"].tolist(), f)

    fig2 = px.bar(top_features, x="Importance", y="Feature", orientation="h", title="Top HAR Features")
    fig2.write_html(f"{PLOTS_DIR}/top_features.html")

    print("\nTraining Complete.")

# RUN
if __name__ == "__main__":
    train_models()
# ml_engine/train_compare.py

import os
import joblib
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

X_train_path = os.path.join(
    BASE_DIR,
    'human_activity_recognition_dataset',
    'UCI_HAR_Dataset',
    'train',
    'X_train.txt'
)

y_train_path = os.path.join(
    BASE_DIR,
    'human_activity_recognition_dataset',
    'UCI_HAR_Dataset',
    'train',
    'y_train.txt'
)

X = pd.read_csv(X_train_path, delim_whitespace=True)
y = pd.read_csv(y_train_path, header=None).values.ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=150),
    "SVM": SVC(probability=True),
    "DecisionTree": DecisionTreeClassifier()
}

results = {}
best_model = None
best_score = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted')
    rec = recall_score(y_test, preds, average='weighted')

    results[name] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec
    }

    if acc > best_score:
        best_score = acc
        best_model = model

# Save best model
model_path = os.path.join(os.path.dirname(__file__), 'best_model.pkl')
joblib.dump(best_model, model_path)

# Save comparison report
report_path = os.path.join(os.path.dirname(__file__), 'model_report.json')
with open(report_path, 'w') as f:
    json.dump(results, f, indent=4)

print("Training completed. Best model saved.")
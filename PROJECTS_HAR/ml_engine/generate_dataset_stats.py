import os
import json
import pandas as pd

DATASET_PATH = r"C:\Users\kphvj\.vscode\Programs\PROJECTS_HAR\datasets\HAR\UCI HAR Dataset\UCI HAR Dataset"
MODELS_DIR = r"C:\Users\kphvj\.vscode\Programs\PROJECTS_HAR\models"
DOMINANT_FEATURES_JSON = os.path.join(MODELS_DIR, "dominant_features.json")
STATS_OUT = os.path.join(MODELS_DIR, "dataset_stats.json")

ACTIVITY_LABELS = {
    0: 'WALKING',
    1: 'WALKING_UPSTAIRS',
    2: 'WALKING_DOWNSTAIRS',
    3: 'SITTING',
    4: 'STANDING',
    5: 'LAYING',
}

def load_dataset():
    train_path = os.path.join(DATASET_PATH, "train")

    # Read all feature names
    features = pd.read_csv(os.path.join(DATASET_PATH, "features.txt"), sep=r"\s+", header=None)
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

    # Read X_train and y_train
    X_train = pd.read_csv(os.path.join(train_path, "X_train.txt"), sep=r"\s+", header=None)
    y_train = pd.read_csv(os.path.join(train_path, "y_train.txt"), header=None).to_numpy().astype(int).ravel()
    
    # Scale labels 1-6 down to 0-5
    y_train = y_train - 1

    X_train.columns = feature_names
    return X_train, y_train

def generate():
    if not os.path.exists(DOMINANT_FEATURES_JSON):
        print("Run train_models.py first to generate dominant_features.json")
        return

    with open(DOMINANT_FEATURES_JSON, 'r') as f:
        top_features = json.load(f)

    print("Loading dataset...")
    X_train, y_train = load_dataset()

    print("Calculating stats...")
    X_train['Activity'] = [ACTIVITY_LABELS.get(y, "UNKNOWN") for y in y_train]
    
    # Calculate Mean, Min, Max, and Std of top features per activity
    stats = {}
    for activity in ACTIVITY_LABELS.values():
        activity_data = X_train[X_train['Activity'] == activity][top_features]
        stats[activity] = {
            feature: {
                "mean": float(activity_data[feature].mean()),
                "min":  float(activity_data[feature].min()),
                "max":  float(activity_data[feature].max()),
                "std":  float(activity_data[feature].std())
            } for feature in top_features
        }
    
    with open(STATS_OUT, "w") as f:
        json.dump(stats, f, indent=4)
        
    print(f"Stats saved to {STATS_OUT}")

if __name__ == "__main__":
    generate()

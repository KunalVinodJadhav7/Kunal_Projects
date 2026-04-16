import os
import json
import joblib
import pandas as pd
import numpy as np

# CONFIG
DATASET_PATH = r"C:\Users\kphvj\.vscode\Programs\PROJECTS_HAR\datasets\HAR\UCI HAR Dataset\UCI HAR Dataset"
MODELS_DIR = "models"
TOP_FEATURES_CSV = "top_features.csv"

def generate_activity_profiles():
    print("Generating Activity Profiles (Top Features Only)...")
    
    # 1. Load Top Features
    if not os.path.exists(TOP_FEATURES_CSV):
        print(f"Error: {TOP_FEATURES_CSV} not found.")
        return
    top_df = pd.read_csv(TOP_FEATURES_CSV)
    top_features = top_df['Feature'].tolist()
    print(f"Tracking {len(top_features)} top features.")

    # 2. Load Dataset
    train_path = os.path.join(DATASET_PATH, "train")
    
    # Read all feature names to find indices
    features_txt = pd.read_csv(os.path.join(DATASET_PATH, "features.txt"), sep=r"\s+", header=None)
    raw_names = features_txt[1].tolist()
    
    # Clean names to match model/csv names
    clean_names = []
    seen = {}
    for name in raw_names:
        name = name.replace("(", "").replace(")", "").replace("-", "_").replace(",", "_")
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        clean_names.append(name)

    # 3. Load X_train and y_train
    print("Loading X_train...")
    X_train = pd.read_csv(os.path.join(train_path, "X_train.txt"), sep=r"\s+", header=None)
    X_train.columns = clean_names
    
    print("Loading y_train...")
    y_train = pd.read_csv(os.path.join(train_path, "y_train.txt"), header=None).to_numpy().astype(int).ravel()
    y_train = y_train - 1 # 1-6 -> 0-5

    # 4. Filter for Top Features
    X_train_top = X_train[top_features].copy()

    # 5. Scale the data (using same scaler as model)
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        # Scaler expects 561 features, so we need to scale ALL then slice
        X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=clean_names)
        X_train_top_scaled = X_train_scaled[top_features]
    else:
        print("Warning: scaler.pkl not found. Using raw statistics (Unscaled).")
        X_train_top_scaled = X_train_top

    # 6. Compute Per-Activity Stats
    profiles = {}
    activity_labels = {
        0: 'WALKING',
        1: 'WALKING_UPSTAIRS',
        2: 'WALKING_DOWNSTAIRS',
        3: 'SITTING',
        4: 'STANDING',
        5: 'LAYING',
    }

    for label_id, activity_name in activity_labels.items():
        mask = (y_train == label_id)
        class_data = X_train_top_scaled[mask]
        
        profiles[activity_name] = {
            'mean': class_data.mean().to_dict(),
            'std':  class_data.std().to_dict()
        }
        print(f"Profile generated for: {activity_name}")

    # 7. Save to JSON
    with open(os.path.join(MODELS_DIR, 'activity_profiles.json'), 'w') as f:
        json.dump(profiles, f, indent=4)
    
    print("\nSuccess: models/activity_profiles.json created.")

if __name__ == "__main__":
    generate_activity_profiles()

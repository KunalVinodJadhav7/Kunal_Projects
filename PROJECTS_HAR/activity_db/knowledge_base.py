"""
activity_db/knowledge_base.py
─────────────────────────────
Local Rule-Based Expert System and Model Vulnerability Map.
Provides Explainable AI (XAI) interpretations without external API calls.
"""

MODEL_VULNERABILITY_MAP = {
    "SVM": {
        "strength": "Highly effective at capturing non-linear boundaries in high-dimensional feature spaces.",
        "vulnerability": "Can fail when overlapping feature distributions act as noise, especially between similar activities like 'Walking' vs 'Walking Upstairs'.",
        "mitigation": "Requires strict feature scaling and potentially PCA for overlapping classes."
    },
    "RandomForest": {
        "strength": "Robust to outliers and non-linear relationships; provides good feature importance.",
        "vulnerability": "Can overfit to the dominant features if tree depth is not constrained, ignoring rare but critical edge-case signals in activities like 'Standing' vs 'Sitting'.",
        "mitigation": "Ensemble gating with simpler models for overlapping distributions."
    },
    "DecisionTree": {
        "strength": "Highly interpretable logic rules.",
        "vulnerability": "Extremely brittle to minor variations in sensor noise; highly prone to overfitting.",
        "mitigation": "Use only for initial coarse-level routing, not final classification."
    },
    "NaiveBayes": {
        "strength": "Very fast inference, handles missing data well.",
        "vulnerability": "Fails significantly because it assumes sensor axes (X, Y, Z) are independent, which is mathematically false for body kinematics.",
        "mitigation": "Do not use as primary classifier; only use as a secondary fast-reject filter."
    },
    "LogisticRegression": {
        "strength": "Provides well-calibrated confidence probabilities.",
        "vulnerability": "Cannot model complex non-linear relationships. Will fail to separate complex dynamic gaits.",
        "mitigation": "Feed it engineered, non-linear features (like FFT magnitude) instead of raw time-series."
    },
    "KNN": {
        "strength": "No training phase required; adapts instantly to new data points.",
        "vulnerability": "Distance metrics degrade in high-dimensional spaces (Curse of Dimensionality). Extremely slow clustering at inference time.",
        "mitigation": "Dimensionality reduction (PCA) is strictly required before KNN."
    },
    "XGBoost": {
        "strength": "State-of-the-art performance on structured data; handles class imbalance well.",
        "vulnerability": "Highly sensitive to hyperparameter tuning. Can memorize the training sensor's specific hardware noise floor.",
        "mitigation": "Strict cross-validation required; apply noise augmentation during training."
    },
    "LightGBM": {
        "strength": "Faster training speed and higher efficiency than XGBoost.",
        "vulnerability": "Prone to overfitting on small datasets. Histogram bucketing can lose precision on micro-movements.",
        "mitigation": "Increase min_data_in_leaf to prevent modeling spurious micro-events."
    }
}

def get_expert_insight(model_name, anomaly_count):
    """
    Returns a rule-based expert interpretation based on the model and the data state.
    """
    insight = {}
    
    # Get model info
    model_info = MODEL_VULNERABILITY_MAP.get(
        model_name, 
        {"vulnerability": "Unknown model behavior in this context."}
    )
    
    insight['model_vuln'] = model_info['vulnerability']
    
    # Apply dynamic rules based on anomaly count
    if anomaly_count == 0:
        insight['diagnostic'] = "Window features align well with established distribution. High confidence in classification logic."
        insight['level'] = "success"
    elif anomaly_count < 3:
        insight['diagnostic'] = "Minor statistical deviation. The model is extrapolating slightly beyond its core training distribution."
        insight['level'] = "warning"
    else:
        insight['diagnostic'] = "Severe Out-of-Distribution (OOD) event detected. Features do not match known normal physical constraints for any class. Likely device displacement or unmodeled novel activity."
        insight['level'] = "danger"
        
    return insight

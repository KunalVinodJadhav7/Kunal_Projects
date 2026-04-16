"""
activity_db/analysis_engine.py
──────────────────────────────
Core logic for research-grade statistical analysis.
Provides:
  - Z-score calculation (Statistical Distance)
  - Range normalization (Min-Max scaling)
  - Dataset distribution lookup
"""

import json
import os
from django.conf import settings

def load_dataset_stats():
    """Load the pre-computed dataset statistics (mean, min, max, std)."""
    stats_path = os.path.join(settings.BASE_DIR, 'models', 'dataset_stats.json')
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            return json.load(f)
    return {}

def calculate_window_metrics(predicted_activity, feature_values):
    """
    Compare a single window's feature values against the dataset statistics
    for the predicted activity.
    
    Returns a list of dicts: [
        {
            'feature': str,
            'window_val': float,
            'ds_mean': float,
            'ds_min': float,
            'ds_max': float,
            'z_score': float,      # (val - mean) / std
            'percentile_pos': float # position on 0-100 scale between min and max
        }, 
        ...
    ]
    """
    all_stats = load_dataset_stats()
    activity_stats = all_stats.get(predicted_activity, {})
    
    metrics = []
    
    for feat_name, val in feature_values.items():
        stats = activity_stats.get(feat_name)
        if not stats:
            continue
            
        mean = stats['mean']
        std  = stats['std']
        f_min = stats['min']
        f_max = stats['max']
        
        # Calculate Z-score (Distance from mean in units of Standard Deviation)
        z_score = (val - mean) / (std + 1e-9)
        
        # Calculate Percentage Position (where it sits between min and max)
        # Clamped between 0 and 100
        if f_max > f_min:
            pos = ((val - f_min) / (f_max - f_min)) * 100
            pos = max(0, min(100, pos))
        else:
            pos = 50.0  # Default to middle if no range
            
        metrics.append({
            'feature': feat_name,
            'window_val': round(val, 6),
            'ds_mean': round(mean, 6),
            'ds_min': round(f_min, 6),
            'ds_max': round(f_max, 6),
            'ds_std': round(std, 6),
            'z_score': round(z_score, 3),
            'percentile_pos': round(pos, 1),
            # Alert levels for UI
            'is_outlier': abs(z_score) > 2.0,  # Research-grade outlier threshold
            'is_extreme': abs(z_score) > 3.0   # Highly unusual data point
        })
        
    return metrics

def get_multi_activity_comparison(feature_values):
    """
    Compares the window features against ALL activities natively.
    Returns a dict mapping activity names to their metric list.
    """
    all_stats = load_dataset_stats()
    results = {}
    for activity in all_stats.keys():
        results[activity] = calculate_window_metrics(activity, feature_values)
    return results

def calculate_consensus_fit(multi_activity_results):
    """
    Identifies which activity baseline has the lowest aggregate Z-score 
    (the statistical best fit).
    """
    fit_scores = {}
    for activity, metrics in multi_activity_results.items():
        if not metrics:
            continue
        # Calculate sum of absolute Z-scores as a simple distance metric
        total_z = sum(abs(m['z_score']) for m in metrics)
        avg_z = total_z / len(metrics)
        fit_scores[activity] = avg_z
        
    # Sort by lowest average Z-score
    sorted_fits = sorted(fit_scores.items(), key=lambda x: x[1])
    
    return {
        'best_fit': sorted_fits[0][0] if sorted_fits else "Unknown",
        'best_score': sorted_fits[0][1] if sorted_fits else 0.0,
        'all_scores': sorted_fits
    }

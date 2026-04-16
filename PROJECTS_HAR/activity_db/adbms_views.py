"""
activity_db/adbms_views.py
────────
Views for the ADBMS Concept Showcase panel.
Access restricted to: admin + researcher roles only.
"""

from django.shortcuts import render
from django.contrib.auth.decorators import login_required

from .rbac import role_required
from .db_inspector import (
    indexing_demo,
    aggregation_demo,
    get_index_info,
    get_table_stats,
    time_query,
    get_query_plan,
)
from .models import ActivityLog, ModelPerformance
from .knowledge_base import MODEL_VULNERABILITY_MAP


@login_required
@role_required('admin', 'researcher')
def adbms_panel(request):
    """
    Main ADBMS showcase panel — tabbed view showing:
      1. Indexing Demo   (indexed vs non-indexed query timing + plan)
      2. Query Plans     (EXPLAIN QUERY PLAN for common queries)
      3. Aggregations    (GROUP BY / AVG / COUNT with visible SQL)
      4. DB Statistics   (row counts, index registry)
    """

    # ── 1. Indexing Demo ────
    index_demo = indexing_demo()

    # ── 2. Query Plans ───────
    # Show plan for a typical join-style query (ActivityLog + User)
    plan_queries = [
        {
            'label': 'Fetch recent logs (ORDER BY timestamp)',
            'sql':   'SELECT * FROM activity_db_activitylog ORDER BY timestamp DESC LIMIT 20',
        },
        {
            'label': 'Filter by activity (indexed column)',
            'sql':   "SELECT * FROM activity_db_activitylog WHERE activity = 'WALKING'",
        },
        {
            'label': 'Filter by inference time',
            'sql':   'SELECT * FROM activity_db_activitylog WHERE inference_time > 0.1',
        },
        {
            'label': 'Join ActivityLog with User',
            'sql': (
                'SELECT u.username, a.activity, a.inference_time '
                'FROM activity_db_activitylog a '
                'JOIN auth_user u ON a.user_id = u.id '
                'ORDER BY a.timestamp DESC LIMIT 10'
            ),
        },
    ]
    for q in plan_queries:
        q['plan'] = get_query_plan(q['sql'])

    # ── 3. Aggregation Demo ──────
    agg = aggregation_demo()

    # ── 4. DB Statistics ─────
    table_stats  = get_table_stats()
    index_info   = get_index_info()

    # ── 5. Live query timing on real ORM queries ──────────
    qs_recent = ActivityLog.objects.select_related('user').order_by('-timestamp')[:20]
    recent_logs, recent_time_ms = time_query(qs_recent)

    qs_perf = ModelPerformance.objects.select_related('experiment').order_by('-created_at')[:20]
    perf_rows, perf_time_ms = time_query(qs_perf)

    # ── 6. Model Analysis & Limitations (NEW) ──────────
    report_path = os.path.join(settings.BASE_DIR, 'models', 'model_report.json')
    model_report = {}
    if os.path.exists(report_path):
        with open(report_path, 'r') as f:
            model_report = json.load(f)

    # Manual mapping of the 15 requirements to model limitations for the dashboard
    intelligence_features = [
        {"id": 1, "name": "Adaptive Thresholding", "limit": "Fixed noise-floor causes false triggers in static environments.", "status": "Active"},
        {"id": 2, "name": "Multi-Feature Gating", "limit": "Single-metric triggers miss complex transitions.", "status": "Active"},
        {"id": 3, "name": "Activity Distribution Modeling", "limit": "Models lack a statistical baseline for 'normal' activity profile.", "status": "Active"},
        {"id": 4, "name": "Distance-Based Validation", "limit": "Models are 'closed-world'; they assume all input fits a known class.", "status": "Active"},
        {"id": 5, "name": "Confidence + Distance Fusion", "limit": "High confidence != High correctness; models can be 'certainly wrong'.", "status": "Active"},
        {"id": 6, "name": "Failure Region Identification", "limit": "Systemic confusion (e.g., Sitting vs Standing) remains unlogged.", "status": "Active"},
        {"id": 7, "name": "Cascaded Model Pipeline", "limit": "High-accuracy models are often too slow for real-time power budgets.", "status": "Active"},
        {"id": 8, "name": "Latency Budgeting", "limit": "Unpredictable execution times lead to frame drops in sensors.", "status": "Pending"},
        {"id": 9, "name": "Temporal Smoothing", "limit": "Sensors produce 'jittery' predictions flickering between states.", "status": "Active"},
        {"id": 10, "name": "Reject Option", "limit": "Standard classifiers lack a native 'uncertain' or 'reject' output.", "status": "Active"},
        {"id": 11, "name": "Out-of-Distribution Detection", "limit": "Novel activities are forced into incorrect known labels.", "status": "Active"},
        {"id": 12, "name": "Compute Efficiency Tracking", "limit": "No feedback loop to optimize battery life vs. inference frequency.", "status": "Active"},
        {"id": 13, "name": "Distributed Model Routing", "limit": "Static workloads waste resources on simple static activities.", "status": "Active"},
        {"id": 14, "name": "Feature Enhancement (FFT/Jerk)", "limit": "Raw time-series lacks resolution to separate similar gaits.", "status": "Active"},
        {"id": 15, "name": "Confidence Calibration", "limit": "Raw probabilities often poorly reflect real-world likelihood.", "status": "Calibrated"},
    ]

    context = {
        # Indexing
        'index_demo':    index_demo,

        # Query Plans
        'plan_queries':  plan_queries,

        # Aggregations
        'agg':           agg,

        # DB Stats
        'table_stats':   table_stats,
        'index_info':    index_info,

        # Live ORM query times
        'recent_logs':      recent_logs,
        'recent_time_ms':   recent_time_ms,
        'perf_rows':        perf_rows,
        'perf_time_ms':     perf_time_ms,

        # Model Analysis (Requirement Tracking)
        'model_report':     model_report,
        'intel_features':   intelligence_features,
        'vuln_map':         MODEL_VULNERABILITY_MAP,
    }

    return render(request, 'adbms_panel.html', context)


import os
import json
from django.conf import settings
from .models import WindowLog
from django.shortcuts import get_object_or_404

from .analysis_engine import calculate_window_metrics, get_multi_activity_comparison, calculate_consensus_fit
from .knowledge_base import get_expert_insight
from .models import AnomalyEvent

@login_required
@role_required('admin', 'researcher')
def researcher_compare(request, window_id):
    """
    Renders a research-grade side-by-side comparison of a single window's features
    against the dataset distribution.
    """
    win = get_object_or_404(WindowLog, id=window_id)
    activity = win.predicted_activity
    
    # Extract features for this window
    user_feats = {}
    if hasattr(win, 'features') and win.features:
        user_feats = win.features.feature_values
    
    # Use the Research Analysis Engine to get Z-scores and Range metrics
    metrics = calculate_window_metrics(activity, user_feats)
    
    # MULTI-ACTIVITY COMPARISON
    multi_metrics = get_multi_activity_comparison(user_feats)
    consensus = calculate_consensus_fit(multi_metrics)
    
    # COUNT ANOMALIES & TRIGGER ACTIVE ADBMS EVENTS
    anomaly_count = 0
    for m in metrics:
        if m['is_extreme']:
            anomaly_count += 1
            # Capture AnomalyEvent automatically if not exists
            AnomalyEvent.objects.get_or_create(
                window_log=win,
                feature_name=m['feature'],
                defaults={
                    'z_score': m['z_score'],
                    'severity': 'Extreme Outlier'
                }
            )
        elif m['is_outlier']:
            anomaly_count += 1
            AnomalyEvent.objects.get_or_create(
                window_log=win,
                feature_name=m['feature'],
                defaults={
                    'z_score': m['z_score'],
                    'severity': 'Outlier'
                }
            )

    # EXPERT SYSTEM INSIGHT
    model_name = "SVM" # Default fallback
    if win.activity_log and win.activity_log.model_version:
        model_name = win.activity_log.model_version.name.split('_')[0] 
        # Typically ModelVersion name might be "SVM_v1.0" or similar, 
        # so this is a heuristic to get model family. If it's pure model_name, we use that.
        
    insight = get_expert_insight(model_name, anomaly_count)
    
    # Construct Full-Spectrum Matrix Rows
    ordered_activities = [act for act, score in consensus['all_scores']]
    matrix_rows = []
    for m in metrics:
        feat = m['feature']
        row = {
            'feature': feat,
            'window_val': m['window_val'],
            'activities': []
        }
        for act in ordered_activities:
            a_metrics = multi_metrics.get(act, [])
            am = next((x for x in a_metrics if x['feature'] == feat), None)
            row['activities'].append(am)
        matrix_rows.append(row)
        
    return render(request, 'researcher_compare.html', {
        'window': win,
        'metrics': metrics,
        'activity': activity,
        'consensus': consensus,
        'insight': insight,
        'model_name': model_name,
        'ordered_activities': ordered_activities,
        'matrix_rows': matrix_rows
    })

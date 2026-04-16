"""
activity_db/db_inspector.py
────────────────────────────
ADBMS Concept Showcase utilities.
Provides:
  - Query timing (perf_counter)
  - SQLite EXPLAIN QUERY PLAN
  - Index registry from sqlite_master
  - Table row-count stats
"""

import time
from django.db import connection


# ─── QUERY TIMING ────────────

def time_query(queryset):
    """
    Evaluate a Django ORM queryset and return (results_list, elapsed_ms).
    Demonstrates: Query Execution Time measurement (ADBMS concept).
    """
    start   = time.perf_counter()
    results = list(queryset)
    elapsed = float(f"{(time.perf_counter() - start) * 1000:.3f}")
    return results, elapsed


def time_raw_sql(sql: str, params=None):
    """
    Run a raw SQL query and return (rows, elapsed_ms).
    """
    start = time.perf_counter()
    with connection.cursor() as cursor:
        cursor.execute(sql, params or [])
        rows = cursor.fetchall()
        cols = [d[0] for d in cursor.description] if cursor.description else []
    elapsed = float(f"{(time.perf_counter() - start) * 1000:.3f}")
    return rows, cols, elapsed


# ─── QUERY PLAN ──────────────

def get_query_plan(sql: str, params=None) -> list:
    """
    Run EXPLAIN QUERY PLAN on any SQL string.
    Returns list of dicts: {id, parent, detail}
    Demonstrates: Query Optimizer / Execution Plan (ADBMS concept).
    """
    explain_sql = f"EXPLAIN {sql}"
    with connection.cursor() as cursor:
        cursor.execute(explain_sql, params or [])
        rows = cursor.fetchall()

    plan = []
    for idx, row in enumerate(rows):
        # Strip leading arrow and whitespace for a cleaner vertical display
        detail = str(row[0]).strip().lstrip('->').strip()
        plan.append({
            'id':      idx,
            'parent':  0,
            'detail':  detail,
        })
    return plan


# ─── INDEX REGISTRY ──────────

def get_index_info() -> list:
    """
    Read all indexes from sqlite_master.
    Returns list of dicts: {name, table, sql}
    Demonstrates: Physical Index Structures (ADBMS concept).
    """
    sql = """
        SELECT indexname as name, tablename as tbl_name, indexdef as sql
        FROM pg_indexes
        WHERE tablename IN (
              'activity_db_activitylog',
              'activity_db_modelversion',
              'activity_db_modelperformance',
              'activity_db_experiment',
              'activity_db_userprofile',
              'auth_user'
        )
        ORDER BY tablename, indexname
    """
    with connection.cursor() as cursor:
        cursor.execute(sql)
        rows = cursor.fetchall()

    return [
        {'name': r[0], 'table': r[1], 'sql': r[2] or '(auto-created by Django)'}
        for r in rows
    ]


# ─── TABLE STATISTICS ────────

def get_table_stats() -> list:
    """
    Return row counts for all HAR-related tables.
    Demonstrates: Data Volume & Statistics (ADBMS concept).
    """
    tables = [
        ('activity_db_activitylog',      'ActivityLog'),
        ('activity_db_modelversion',     'ModelVersion'),
        ('activity_db_modelperformance', 'ModelPerformance'),
        ('activity_db_experiment',       'Experiment'),
        ('activity_db_userprofile',      'UserProfile'),
        ('auth_user',                    'User'),
    ]
    stats = []
    for tbl, label in tables:
        try:
            with connection.cursor() as cursor:
                cursor.execute(f"SELECT COUNT(*) FROM \"{tbl}\"")
                count = cursor.fetchone()[0]
        except Exception:
            count = 'N/A'
        stats.append({'table': label, 'db_name': tbl, 'rows': count})
    return stats


# ─── INDEXING DEMO ───────────

def indexing_demo() -> dict:
    """
    Run the same logical query two ways to demonstrate index benefit:
      1. Filtered on 'activity' (indexed column)   → fast
      2. Filtered on 'fuzzy_label' (NOT indexed)   → slower

    Returns timing and row counts for both.
    Demonstrates: B-tree Index Scan vs Full Table Scan (ADBMS concept).
    """
    # Query 1: indexed column (activity has db_index=True)
    sql_indexed = (
        "SELECT COUNT(*) FROM activity_db_activitylog "
        "WHERE activity = 'WALKING'"
    )
    try:
        rows_i, _, time_i = time_raw_sql(sql_indexed)
        count_i = rows_i[0][0] if rows_i else 0
        plan_i  = get_query_plan(sql_indexed)
    except Exception:
        count_i, time_i, plan_i = 0, 0, []

    # Query 2: non-indexed column (inference_time has no index)
    sql_nonindexed = (
        "SELECT COUNT(*) FROM activity_db_activitylog "
        "WHERE inference_time > 0.5"
    )
    try:
        rows_n, _, time_n = time_raw_sql(sql_nonindexed)
        count_n = rows_n[0][0] if rows_n else 0
        plan_n  = get_query_plan(sql_nonindexed)
    except Exception:
        count_n, time_n, plan_n = 0, 0, []

    return {
        'indexed': {
            'sql':     sql_indexed,
            'column':  'activity  (db_index=True)',
            'time_ms': time_i,
            'rows':    count_i,
            'plan':    plan_i,
        },
        'non_indexed': {
            'sql':     sql_nonindexed,
            'column':  'inference_time  (no index)',
            'time_ms': time_n,
            'rows':    count_n,
            'plan':    plan_n,
        },
    }


# ─── AGGREGATION DEMO ────────

def aggregation_demo() -> dict:
    """
    Run GROUP BY + AVG queries manually (visible SQL).
    Demonstrates: Aggregation Functions, GROUP BY (ADBMS concept).
    """
    sql_dist = """
        SELECT activity, COUNT(*) as cnt
        FROM activity_db_activitylog
        GROUP BY activity
        ORDER BY cnt DESC
    """
    rows_d, cols_d, time_d = time_raw_sql(sql_dist)

    sql_avg = """
        SELECT activity,
               ROUND(AVG(inference_time)::numeric, 6) as avg_infer
        FROM activity_db_activitylog
        GROUP BY activity
        ORDER BY avg_infer DESC
    """
    rows_a, cols_a, time_a = time_raw_sql(sql_avg)

    return {
        'distribution': {
            'sql':     sql_dist,
            'cols':    cols_d,
            'rows':    rows_d,
            'time_ms': time_d,
        },
        'averages': {
            'sql':     sql_avg,
            'cols':    cols_a,
            'rows':    rows_a,
            'time_ms': time_a,
        },
    }

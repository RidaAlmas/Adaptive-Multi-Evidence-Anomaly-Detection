import os
import sqlite3
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

# Database file location in backend directory
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anomaly_detection.db")

def get_connection() -> sqlite3.Connection:
    """Creates a connection to SQLite database with Row mapping enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ---------------------------------------------------------
# INITIALIZE DATABASE
# ---------------------------------------------------------
def init_database() -> None:
    """Initializes tables for prediction history and adaptive memory events."""
    conn = get_connection()
    cursor = conn.cursor()

    # -----------------------------------------------------
    # PREDICTION HISTORY
    # -----------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT,
            product TEXT,
            prediction TEXT,
            is_anomaly INTEGER,
            fusion_score REAL,
            decision_threshold REAL,
            confidence REAL,
            memory_evidence REAL,
            flow_evidence REAL,
            grounding_evidence REAL,
            has_defect_hotspot INTEGER,
            defect_bbox TEXT,
            system_mode TEXT,
            device TEXT,
            grounding_score REAL,
            memory_similarity REAL,
            flow_log_likelihood REAL,
            flow_anomaly_score REAL,
            combined_anomaly_score REAL,
            final_decision TEXT
        )
    """)

    # Check and migrate existing database tables if columns are missing
    cursor.execute("PRAGMA table_info(predictions)")
    existing_cols = {row["name"] for row in cursor.fetchall()}
    stage2_cols = {
        "grounding_score": "REAL",
        "memory_similarity": "REAL",
        "flow_log_likelihood": "REAL",
        "flow_anomaly_score": "REAL",
        "combined_anomaly_score": "REAL",
        "final_decision": "TEXT"
    }
    for col, col_type in stage2_cols.items():
        if col not in existing_cols:
            cursor.execute(f"ALTER TABLE predictions ADD COLUMN {col} {col_type}")

    # -----------------------------------------------------
    # ADAPTIVE MEMORY EVENTS
    # -----------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS adaptive_updates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            update_id INTEGER,
            drift_index REAL,
            prototypes_total INTEGER,
            status TEXT
        )
    """)

    conn.commit()
    conn.close()

    print("[Database] Initialized successfully")
    print(f"[Database] Location: {DB_PATH}")

# ---------------------------------------------------------
# SAVE PREDICTION
# ---------------------------------------------------------
def save_prediction(record: Dict[str, Any]) -> int:
    """
    Saves a prediction record into the SQLite database.
    Returns the auto-incremented record ID.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Serialize defect_bbox to JSON string if it's a collection or non-string
    defect_bbox = record.get("defect_bbox")
    if isinstance(defect_bbox, (list, tuple, dict)):
        defect_bbox_str = json.dumps(defect_bbox)
    elif defect_bbox is not None:
        defect_bbox_str = str(defect_bbox)
    else:
        defect_bbox_str = None

    cursor.execute("""
        INSERT INTO predictions (
            timestamp,
            filename,
            product,
            prediction,
            is_anomaly,
            fusion_score,
            decision_threshold,
            confidence,
            memory_evidence,
            flow_evidence,
            grounding_evidence,
            has_defect_hotspot,
            defect_bbox,
            system_mode,
            device,
            grounding_score,
            memory_similarity,
            flow_log_likelihood,
            flow_anomaly_score,
            combined_anomaly_score,
            final_decision
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("timestamp", datetime.now().isoformat()),
        record.get("filename", "unknown.png"),
        record.get("product", "Bottle"),
        record.get("prediction", "NORMAL"),
        int(record.get("is_anomaly", 0)),
        float(record.get("fusion_score", 0.0)),
        float(record.get("decision_threshold", 0.7649)),
        float(record.get("confidence", 0.0)),
        float(record.get("memory_evidence", 0.0)),
        float(record.get("flow_evidence", 0.0)),
        float(record.get("grounding_evidence", 0.0)),
        int(bool(record.get("has_defect_hotspot", 0))),
        defect_bbox_str,
        str(record.get("system_mode", "standard")),
        str(record.get("device", "cpu")),
        float(record.get("grounding_score", record.get("grounding_evidence", 0.0))),
        float(record.get("memory_similarity", max(0.0, 1.0 - record.get("memory_evidence", 0.0)))),
        float(record.get("flow_log_likelihood", 0.0)),
        float(record.get("flow_anomaly_score", record.get("flow_evidence", 0.0))),
        float(record.get("combined_anomaly_score", record.get("fusion_score", 0.0))),
        str(record.get("final_decision", record.get("prediction", "NORMAL")))
    ))

    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id

# ---------------------------------------------------------
# GET PREDICTIONS
# ---------------------------------------------------------
def get_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Fetches the most recent predictions from database, ordered descending by ID.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()

    results = []
    for r in rows:
        item = dict(r)
        # Parse defect_bbox if JSON formatted
        if item.get("defect_bbox"):
            try:
                item["defect_bbox"] = json.loads(item["defect_bbox"])
            except Exception:
                pass
        item["is_anomaly"] = bool(item.get("is_anomaly"))
        item["has_defect_hotspot"] = bool(item.get("has_defect_hotspot"))
        results.append(item)

    conn.close()
    return results

# ---------------------------------------------------------
# GET STATISTICS
# ---------------------------------------------------------
def get_statistics() -> Dict[str, Any]:
    """
    Aggregates metrics and statistics across all prediction records.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM predictions")
    total_predictions = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM predictions WHERE is_anomaly = 1")
    anomalies_detected = cursor.fetchone()[0] or 0

    cursor.execute("SELECT COUNT(*) FROM predictions WHERE is_anomaly = 0")
    normal_products = cursor.fetchone()[0] or 0

    anomaly_rate = round((anomalies_detected / total_predictions * 100), 2) if total_predictions > 0 else 0.0

    cursor.execute("SELECT AVG(confidence) FROM predictions")
    avg_conf_row = cursor.fetchone()[0]
    average_confidence = round(float(avg_conf_row), 2) if avg_conf_row is not None else 0.0

    cursor.execute("SELECT AVG(fusion_score) FROM predictions")
    avg_score_row = cursor.fetchone()[0]
    average_fusion_score = round(float(avg_score_row), 4) if avg_score_row is not None else 0.0

    conn.close()

    return {
        "total_predictions": total_predictions,
        "anomalies_detected": anomalies_detected,
        "normal_products": normal_products,
        "anomaly_rate": anomaly_rate,
        "average_confidence": average_confidence,
        "average_fusion_score": average_fusion_score
    }

# ---------------------------------------------------------
# SAVE ADAPTIVE MEMORY UPDATE
# ---------------------------------------------------------
def save_adaptive_update(update_data: Dict[str, Any]) -> int:
    """
    Records an online continual adaptation event into adaptive_updates table.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO adaptive_updates (
            timestamp,
            update_id,
            drift_index,
            prototypes_total,
            status
        ) VALUES (?, ?, ?, ?, ?)
    """, (
        update_data.get("timestamp", datetime.now().isoformat()),
        int(update_data.get("update_id", 0)),
        float(update_data.get("drift_index", 0.0)),
        int(update_data.get("prototypes_total", 0)),
        str(update_data.get("status", "Nominal Adaptation"))
    ))

    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id

# ---------------------------------------------------------
# GET ADAPTIVE UPDATES
# ---------------------------------------------------------
def get_adaptive_updates(limit: int = 20) -> List[Dict[str, Any]]:
    """
    Fetches recent online adaptation logs.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM adaptive_updates
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    results = [dict(r) for r in rows]

    conn.close()
    return results

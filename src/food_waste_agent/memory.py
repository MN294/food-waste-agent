
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

DEFAULT_DB_PATH = Path("data/agent_memory.db")


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database(db_path=DEFAULT_DB_PATH):

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS decisions (

                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,

                store_nbr INTEGER NOT NULL,
                item_nbr INTEGER NOT NULL,

                predicted_sales REAL,
                stock_on_hand REAL,

                recommended_action TEXT NOT NULL,
                reason TEXT,

                approval_status TEXT DEFAULT 'pending',

                executed_action TEXT,

                outcome TEXT,

                created_at TEXT NOT NULL
            )
        """)

        connection.commit()


# ============================================================
# SAVE DECISION
# ============================================================

def save_decision(
    store_nbr,
    item_nbr,
    recommended_action,
    predicted_sales=None,
    stock_on_hand=None,
    reason=None,
    db_path=DEFAULT_DB_PATH
):

    initialize_database(db_path)

    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:

        cursor = connection.execute("""
            INSERT INTO decisions (
                store_nbr,
                item_nbr,
                predicted_sales,
                stock_on_hand,
                recommended_action,
                reason,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            store_nbr,
            item_nbr,
            predicted_sales,
            stock_on_hand,
            recommended_action,
            reason,
            created_at
        ))

        return cursor.lastrowid


# ============================================================
# UPDATE HUMAN APPROVAL
# ============================================================

def update_approval(
    decision_id,
    approval_status,
    db_path=DEFAULT_DB_PATH
):

    allowed_statuses = {
        "approved",
        "rejected",
        "pending",
        "not_required",
        "manual_review_required"
    }

    if approval_status not in allowed_statuses:
        raise ValueError("Invalid approval status.")

    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:

        cursor = connection.execute("""
            UPDATE decisions
            SET approval_status = ?
            WHERE decision_id = ?
        """, (
            approval_status,
            decision_id
        ))

        if cursor.rowcount == 0:
            raise LookupError("Decision not found.")


# ============================================================
# RECORD ACTION OUTCOME
# ============================================================

def record_outcome(
    decision_id,
    executed_action="markdown",
    outcome="success",
    db_path=DEFAULT_DB_PATH
):

    # Validate outcome
    if not isinstance(outcome, str):
        raise ValueError("Outcome must be a string.")

    outcome = outcome.strip().lower()

    if outcome not in {"success", "failure"}:
        raise ValueError(
            "Outcome must be either 'success' or 'failure'."
        )

    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:

        cursor = connection.execute("""
            UPDATE decisions
            SET executed_action = ?,
                outcome = ?
            WHERE decision_id = ?
        """, (
            executed_action,
            outcome,
            decision_id
        ))

        if cursor.rowcount == 0:
            raise LookupError("Decision not found.")


# ============================================================
# RETRIEVE PREVIOUS DECISIONS
# ============================================================


def get_previous_decisions(
    store_nbr=None,
    item_nbr=None,
    limit=None,
    db_path=DEFAULT_DB_PATH
):

    initialize_database(db_path)

    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive.")

    query = "SELECT * FROM decisions WHERE 1=1"
    params = []

    if store_nbr is not None:
        query += " AND store_nbr = ?"
        params.append(store_nbr)

    if item_nbr is not None:
        query += " AND item_nbr = ?"
        params.append(item_nbr)

    query += " ORDER BY created_at DESC"

    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with sqlite3.connect(db_path) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            query,
            params
        ).fetchall()

        return [dict(row) for row in rows]

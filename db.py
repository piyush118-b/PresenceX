"""
db.py — PresenceX Database Abstraction Layer
============================================
Handles all interactions with PostgreSQL + pgvector.

Schema:
  TABLE users       — identity registry (name, member_id, biometric_vector)
  TABLE attendance  — daily in/out log  (user_id, date, in_time, out_time)
"""

import psycopg2
import psycopg2.extras
import numpy as np
from datetime import date, datetime
from typing import Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONNECTION CONFIG (matches docker-compose.yml)
# ─────────────────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "127.0.0.1",  # explicit IPv4 — avoids Mac's ::1 (IPv6) resolution issue
    "port":     5555,         # mapped from Docker container's 5432
    "dbname":   "presencex",
    "user":     "presencex",
    "password": "presencex_secret",
}

COSINE_THRESHOLD = 0.40   # Faces with cosine distance > this are treated as strangers


def get_connection():
    """Return a fresh psycopg2 connection."""
    return psycopg2.connect(**DB_CONFIG)


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────
def init_db():
    """
    Create the pgvector extension and all required tables if they don't exist.
    Safe to call on every app startup — uses IF NOT EXISTS guards.
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Enable pgvector
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Users table — one row per enrolled person
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id             SERIAL PRIMARY KEY,
                    name           TEXT        NOT NULL,
                    member_id      TEXT        UNIQUE NOT NULL,
                    face_vector    VECTOR(128),           -- FaceNet 128-dim embedding
                    profile_image  BYTEA,                 -- JPEG bytes stored directly in DB
                    created_at     TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # Create an HNSW index for approximate nearest-neighbour cosine search
            # This is what makes search O(log n) instead of O(n)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS users_face_vector_hnsw
                ON users USING hnsw (face_vector vector_cosine_ops);
            """)

            # Attendance table — one row per person per day
            cur.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id          SERIAL PRIMARY KEY,
                    user_id     INTEGER     NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    member_id   TEXT        NOT NULL,
                    name        TEXT        NOT NULL,
                    att_date    DATE        NOT NULL,
                    in_time     TIME,
                    out_time    TIME,
                    UNIQUE (member_id, att_date)          -- Composite PK: one row per person per day
                );
            """)

        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# USER REGISTRATION
# ─────────────────────────────────────────────────────────────────────────────
def register_user(name: str, member_id: str, embedding: list,
                  image_bytes: bytes = None) -> bool:
    """
    Insert or update a user's face vector + profile photo in the database.
    image_bytes: raw JPEG/PNG bytes to store as BYTEA (optional).
    Returns True on success.
    """
    vector_str = "[" + ",".join(str(round(float(v), 6)) for v in embedding) + "]"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO users (name, member_id, face_vector, profile_image)
                VALUES (%s, %s, %s::vector, %s)
                ON CONFLICT (member_id)
                DO UPDATE SET name          = EXCLUDED.name,
                              face_vector   = EXCLUDED.face_vector,
                              profile_image = EXCLUDED.profile_image;
            """, (name, member_id, vector_str,
                   psycopg2.Binary(image_bytes) if image_bytes else None))
        conn.commit()
    return True


def user_exists(member_id: str) -> bool:
    """Check whether a member ID is already registered."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM users WHERE member_id = %s LIMIT 1;", (member_id,))
            return cur.fetchone() is not None


def update_user(old_member_id: str, new_name: str, new_member_id: str) -> Tuple[bool, str]:
    """
    Update a user's name and/or member_id.
    Also cascades the new member_id to their attendance records.
    Returns (success, message).
    """
    if not user_exists(old_member_id):
        return False, f"No user found with ID '{old_member_id}'."

    # If new_member_id already taken by a DIFFERENT user, block it
    if new_member_id != old_member_id and user_exists(new_member_id):
        return False, f"Member ID '{new_member_id}' is already in use by another user."

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Update users table
            cur.execute("""
                UPDATE users
                SET    name      = %s,
                       member_id = %s
                WHERE  member_id = %s;
            """, (new_name, new_member_id, old_member_id))

            # Cascade member_id & name change to attendance table
            cur.execute("""
                UPDATE attendance
                SET    member_id = %s,
                       name      = %s
                WHERE  member_id = %s;
            """, (new_member_id, new_name, old_member_id))

        conn.commit()
    return True, f"✅ User updated: '{new_name}' (ID: {new_member_id})"


def delete_user(member_id: str) -> Tuple[bool, str]:
    """
    Permanently delete a user and all their attendance records.
    The ON DELETE CASCADE on the attendance table handles cleanup automatically.
    Returns (success, message).
    """
    if not user_exists(member_id):
        return False, f"No user found with ID '{member_id}'."

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE member_id = %s;", (member_id,))
        conn.commit()
    return True, f"🗑️ User '{member_id}' and all their attendance records deleted."


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR SEARCH  (THE CORE OF THE SYSTEM)
# ─────────────────────────────────────────────────────────────────────────────
def find_best_match(embedding: list) -> Tuple[Optional[str], Optional[str], float]:
    """
    Use pgvector's cosine distance operator (<=>)  to find the nearest face.

    Returns:
        (name, member_id, cosine_distance)  — name/member_id are None if no match.
    """
    vector_str = "[" + ",".join(str(round(float(v), 6)) for v in embedding) + "]"
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("""
                SELECT name, member_id,
                       (face_vector <=> %s::vector) AS distance
                FROM   users
                ORDER  BY distance ASC
                LIMIT  1;
            """, (vector_str,))
            row = cur.fetchone()

    if row is None:
        return None, None, 1.0

    distance = float(row["distance"])
    if distance <= COSINE_THRESHOLD:
        return row["name"], row["member_id"], distance
    return None, None, distance


# ─────────────────────────────────────────────────────────────────────────────
# ATTENDANCE LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def _get_today_record(cur, member_id: str, today: date):
    """Helper: fetch today's attendance row for a member."""
    cur.execute("""
        SELECT id, in_time, out_time
        FROM   attendance
        WHERE  member_id = %s AND att_date = %s;
    """, (member_id, today))
    return cur.fetchone()


def mark_in(name: str, member_id: str) -> Tuple[bool, str]:
    """
    Mark Check-IN for today.
    Returns (success: bool, message: str)
    """
    today    = date.today()
    now_time = datetime.now().strftime("%H:%M:%S")

    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            record = _get_today_record(cur, member_id, today)

            if record is None:
                # ✅ Case A: First IN of the day
                cur.execute("""
                    INSERT INTO attendance (user_id, member_id, name, att_date, in_time)
                    VALUES (
                        (SELECT id FROM users WHERE member_id = %s),
                        %s, %s, %s, %s
                    );
                """, (member_id, member_id, name, today, now_time))
                conn.commit()
                return True, f"✅ Check-IN recorded for {name} at {now_time}"

            else:
                # ❌ Case B: Already checked in today
                return False, f"⚠️ {name} already checked IN today at {record['in_time']}. No duplicate entry."


def mark_out(name: str, member_id: str) -> Tuple[bool, str]:
    """
    Mark Check-OUT for today.
    Returns (success: bool, message: str)
    """
    today    = date.today()
    now_time = datetime.now().strftime("%H:%M:%S")

    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            record = _get_today_record(cur, member_id, today)

            if record is None:
                # ❌ Case C: No IN record — cannot mark OUT
                return False, f"❌ No Check-IN record found for {name} today. Mark IN first."

            elif record["out_time"] is not None:
                # ❌ Case B: Already checked out today
                return False, f"⚠️ {name} already checked OUT today at {record['out_time']}. No duplicate entry."

            else:
                # ✅ Case A: First OUT of the day
                cur.execute("""
                    UPDATE attendance
                    SET    out_time = %s
                    WHERE  id = %s;
                """, (now_time, record["id"]))
                conn.commit()
                return True, f"✅ Check-OUT recorded for {name} at {now_time}"


# ─────────────────────────────────────────────────────────────────────────────
# ATTENDANCE HISTORY QUERIES
# ─────────────────────────────────────────────────────────────────────────────
def get_all_attendance():
    """Return all attendance records as a list of dicts."""
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("""
                SELECT name, member_id, att_date::text AS date,
                       COALESCE(in_time::text,  '—') AS "In Time",
                       COALESCE(out_time::text, '—') AS "Out Time"
                FROM   attendance
                ORDER  BY att_date DESC, in_time ASC;
            """)
            return [dict(row) for row in cur.fetchall()]


def get_today_stats():
    """Return count of check-ins and check-outs for today."""
    today = date.today()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*)                              AS total_today,
                    COUNT(*) FILTER (WHERE out_time IS NOT NULL) AS checked_out
                FROM attendance
                WHERE att_date = %s;
            """, (today,))
            row = cur.fetchone()
            return {"total_today": row[0], "checked_out": row[1]}


def get_all_users():
    """Return all registered users (without image bytes)."""
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("SELECT name, member_id, created_at FROM users ORDER BY created_at DESC;")
            return [dict(row) for row in cur.fetchall()]


def get_all_users_with_images():
    """Return all users including their profile_image BYTEA for gallery display."""
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("""
                SELECT name, member_id, profile_image,
                       created_at::text AS enrolled_on
                FROM   users
                ORDER  BY created_at DESC;
            """)
            rows = []
            for row in cur.fetchall():
                rows.append({
                    "name":        row["name"],
                    "member_id":   row["member_id"],
                    "enrolled_on": row["enrolled_on"],
                    "image_bytes": bytes(row["profile_image"]) if row["profile_image"] else None,
                })
            return rows


def add_profile_image_column():
    """Safe migration: add profile_image column if not already present."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                ALTER TABLE users
                ADD COLUMN IF NOT EXISTS profile_image BYTEA;
            """)
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# MIGRATION HELPER  — import old CSV + Pickle data into Postgres
# ─────────────────────────────────────────────────────────────────────────────
def migrate_from_pickle(pkl_path: str):
    """
    One-time migration utility.
    Reads embeddings from a .pkl file and upserts them into the users table.
    """
    import pickle, os
    if not os.path.exists(pkl_path):
        return 0

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    embeddings   = data.get("embeddings", [])
    names        = data.get("names", [])
    roll_numbers = data.get("roll_numbers", [])

    migrated = 0
    for emb, name, roll in zip(embeddings, names, roll_numbers):
        try:
            register_user(name, str(roll), emb)
            migrated += 1
        except Exception as e:
            print(f"  Skip {name}/{roll}: {e}")

    return migrated

"""SQLite database initialization, migrations, and connection helpers for TerraLens."""

from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS scenes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sensor TEXT,
    captured_at TEXT NOT NULL,
    crs TEXT,
    bounds_json TEXT,
    width_px INTEGER,
    height_px INTEGER,
    bands INTEGER,
    file_path TEXT NOT NULL,
    sha256 TEXT,
    is_synthetic INTEGER NOT NULL DEFAULT 0 CHECK (is_synthetic IN (0, 1)),
    source_label TEXT NOT NULL DEFAULT 'Local archive',
    metadata_json TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS tiles (
    id TEXT PRIMARY KEY,
    scene_id TEXT NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    row_idx INTEGER NOT NULL,
    col_idx INTEGER NOT NULL,
    px_x_min INTEGER NOT NULL DEFAULT 0,
    px_y_min INTEGER NOT NULL DEFAULT 0,
    px_x_max INTEGER NOT NULL DEFAULT 0,
    px_y_max INTEGER NOT NULL DEFAULT 0,
    cell_id TEXT NOT NULL DEFAULT '',
    cells_json TEXT NOT NULL DEFAULT '[]',
    crs TEXT NOT NULL DEFAULT '',
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL,
    y_max REAL NOT NULL,
    footprint_json TEXT NOT NULL DEFAULT '{}',
    captured_at TEXT NOT NULL DEFAULT '',
    sensor TEXT,
    valid_pixel_fraction REAL NOT NULL DEFAULT 1.0,
    cloud_fraction REAL NOT NULL DEFAULT 0.0,
    source_sha256 TEXT NOT NULL DEFAULT '',
    thumbnail_path TEXT,
    file_path TEXT,
    embedding_model TEXT,
    embedding_tier TEXT,
    embedding_dim INTEGER,
    faiss_id INTEGER UNIQUE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (scene_id, row_idx, col_idx)
);

CREATE TABLE IF NOT EXISTS change_candidates (
    id TEXT PRIMARY KEY,
    before_tile_id TEXT REFERENCES tiles(id) ON DELETE SET NULL,
    after_tile_id TEXT REFERENCES tiles(id) ON DELETE SET NULL,
    scene_before_id TEXT,
    scene_after_id TEXT,
    cell_id TEXT,
    change_score REAL NOT NULL,
    confidence REAL NOT NULL,
    change_type TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'needs_review', 'suppressed')),
    suppression_reason TEXT,
    before_date TEXT,
    after_date TEXT,
    residual_shift_px REAL,
    bbox_json TEXT,
    pixel_bbox_json TEXT,
    geometry_json TEXT,
    before_image_path TEXT,
    after_image_path TEXT,
    mask_overlay_path TEXT,
    explanation_json TEXT NOT NULL DEFAULT '{}',
    config_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    entity_type TEXT,
    entity_id TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    prev_hash TEXT,
    entry_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_tiles_scene_id ON tiles(scene_id);
CREATE INDEX IF NOT EXISTS idx_change_candidates_status ON change_candidates(status);
CREATE INDEX IF NOT EXISTS idx_audit_log_created_at ON audit_log(created_at);

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
END;
"""

MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "scenes": [
        ("sha256", "TEXT"),
    ],
    "tiles": [
        ("px_x_min", "INTEGER NOT NULL DEFAULT 0"),
        ("px_y_min", "INTEGER NOT NULL DEFAULT 0"),
        ("px_x_max", "INTEGER NOT NULL DEFAULT 0"),
        ("px_y_max", "INTEGER NOT NULL DEFAULT 0"),
        ("cell_id", "TEXT NOT NULL DEFAULT ''"),
        ("cells_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("crs", "TEXT NOT NULL DEFAULT ''"),
        ("footprint_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("captured_at", "TEXT NOT NULL DEFAULT ''"),
        ("sensor", "TEXT"),
        ("valid_pixel_fraction", "REAL NOT NULL DEFAULT 1.0"),
        ("source_sha256", "TEXT NOT NULL DEFAULT ''"),
        ("thumbnail_path", "TEXT"),
        ("embedding_tier", "TEXT"),
        ("faiss_id", "INTEGER"),
    ],
    "change_candidates": [
        ("scene_before_id", "TEXT"),
        ("scene_after_id", "TEXT"),
        ("cell_id", "TEXT"),
        ("suppression_reason", "TEXT"),
        ("before_date", "TEXT"),
        ("after_date", "TEXT"),
        ("residual_shift_px", "REAL"),
        ("bbox_json", "TEXT"),
        ("pixel_bbox_json", "TEXT"),
        ("before_image_path", "TEXT"),
        ("after_image_path", "TEXT"),
        ("mask_overlay_path", "TEXT"),
        ("explanation_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("config_json", "TEXT NOT NULL DEFAULT '{}'"),
    ],
}


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and WAL mode enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _apply_column_migrations(conn: sqlite3.Connection) -> None:
    """Add any newly introduced columns to pre-existing SQLite tables."""
    for table, columns in MIGRATIONS.items():
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in columns:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")


def _upgrade_change_candidates_table(conn: sqlite3.Connection) -> None:
    """Upgrade pre-Part-4 change_candidates table if 'suppressed' status is absent."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='change_candidates'"
    ).fetchone()
    if row and row["sql"] and "'suppressed'" not in str(row["sql"]):
        conn.execute("DROP TABLE change_candidates;")
        conn.executescript(SCHEMA_SQL)


def init_db(db_path: Path) -> None:
    """Initialize SQLite schema, migrations, and append-only triggers idempotently."""
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        _upgrade_change_candidates_table(conn)
        _apply_column_migrations(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scenes_sha256 ON scenes(sha256);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tiles_cell_id ON tiles(cell_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tiles_faiss_id ON tiles(faiss_id);")
        conn.commit()
    finally:
        conn.close()


def check_db_ready(db_path: Path) -> bool:
    """Verify that the SQLite database is reachable and core tables exist."""
    if not db_path.exists():
        return False
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
            "('scenes', 'tiles', 'change_candidates', 'audit_log')"
        ).fetchall()
        return len(rows) == 4
    finally:
        conn.close()


def get_archive_counts(db_path: Path) -> dict[str, int]:
    """Return current scene and tile counts from SQLite (0 if DB not ready)."""
    if not check_db_ready(db_path):
        return {"scene_count": 0, "tile_count": 0}
    conn = get_connection(db_path)
    try:
        scene_count = int(conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0])
        tile_count = int(conn.execute("SELECT COUNT(*) FROM tiles").fetchone()[0])
        return {"scene_count": scene_count, "tile_count": tile_count}
    finally:
        conn.close()

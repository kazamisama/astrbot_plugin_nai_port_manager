"""SQLite generation records and local storage for original PNG files."""

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image


_RECORD_FIELDS = """
    SELECT r.run_id, r.origin, r.sender, r.message_id, r.created_at, r.payload,
           r.status, r.delivery, r.error, a.asset_id, a.sha256,
           (SELECT d.previous_run_id FROM rerolls d WHERE d.run_id = r.run_id) AS previous_run_id
"""
_RECORDS = _RECORD_FIELDS + " FROM runs AS r LEFT JOIN assets AS a ON a.run_id = r.run_id"
_OUTPUT_RECORDS = _RECORD_FIELDS + " FROM runs AS r JOIN run_outputs AS a ON a.run_id = r.run_id"


# Inputs shared by multiple edits appear once, linked to their most recent use.
_GALLERY = """
    WITH gallery AS (
        SELECT r.rowid AS seq, a.asset_id, r.run_id, r.created_at, a.filename, a.sha256,
               'image/png' AS mime_type, COALESCE(json_extract(r.payload, '$.action'), 'generate') AS kind,
               a.role AS variant
        FROM run_outputs a JOIN runs r ON r.run_id = a.run_id
        UNION ALL
        SELECT MAX(r.rowid), s.asset_id, r.run_id, r.created_at, s.filename, s.sha256, s.mime_type, 'source', NULL
        FROM input_sources s JOIN runs r ON r.run_id = s.run_id
        WHERE s.parent_run_id IS NULL GROUP BY s.asset_id
        UNION ALL
        SELECT MAX(r.rowid), m.asset_id, r.run_id, r.created_at, m.filename, m.sha256, m.mime_type, 'mask', NULL
        FROM edit_masks m JOIN runs r ON r.run_id = m.run_id GROUP BY m.asset_id
    )
    SELECT * FROM gallery
"""


def _record(row: sqlite3.Row) -> dict:
    record = dict(row)
    record["payload"] = json.loads(record["payload"])
    return record


class RecordStore:
    """A single plugin instance owns recovery for its data directory."""

    def __init__(self, root: Path):
        self.images = Path(root) / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.database = Path(root) / "records.sqlite3"
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    origin TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    delivery TEXT NOT NULL DEFAULT 'pending',
                    error TEXT,
                    expected_sha256 TEXT,
                    UNIQUE (origin, sender, message_id)
                );
                CREATE TABLE IF NOT EXISTS rerolls (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                    previous_run_id TEXT NOT NULL REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS edit_sources (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                    asset_id TEXT NOT NULL,
                    parent_run_id TEXT REFERENCES runs(run_id),
                    message_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_references (
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    role TEXT NOT NULL CHECK (role IN ('character','style')),
                    asset_id TEXT NOT NULL, parent_run_id TEXT REFERENCES runs(run_id),
                    message_id TEXT NOT NULL, sha256 TEXT NOT NULL,
                    filename TEXT NOT NULL, mime_type TEXT NOT NULL,
                    PRIMARY KEY (run_id, role)
                );
                CREATE VIEW IF NOT EXISTS input_sources AS
                    SELECT run_id, asset_id, parent_run_id, message_id, sha256, filename, mime_type FROM edit_sources
                    UNION ALL
                    SELECT run_id, asset_id, parent_run_id, message_id, sha256, filename, mime_type FROM run_references;
                CREATE TABLE IF NOT EXISTS edit_masks (
                    run_id TEXT PRIMARY KEY REFERENCES edit_sources(run_id),
                    asset_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upscale_sizes (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                    input_width INTEGER NOT NULL, input_height INTEGER NOT NULL,
                    output_width INTEGER, output_height INTEGER
                );
                CREATE TABLE IF NOT EXISTS templates (
                    owner TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (owner, name)
                );
                CREATE TABLE IF NOT EXISTS template_versions (
                    owner TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
                    body TEXT NOT NULL, source_run_id TEXT, created_at TEXT NOT NULL,
                    PRIMARY KEY (owner, name, version)
                );
                CREATE TABLE IF NOT EXISTS run_templates (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id), owner TEXT NOT NULL,
                    name TEXT NOT NULL, version INTEGER NOT NULL, variables TEXT NOT NULL, overrides TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL UNIQUE REFERENCES runs(run_id),
                    filename TEXT NOT NULL UNIQUE,
                    sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS output_variants (
                    run_id TEXT NOT NULL REFERENCES runs(run_id), role TEXT NOT NULL,
                    asset_id TEXT NOT NULL UNIQUE, filename TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL,
                    PRIMARY KEY (run_id, role)
                );
                CREATE VIEW IF NOT EXISTS run_outputs AS
                    SELECT a.*, CASE WHEN json_extract(r.payload, '$.action') = 'bg-removal'
                                     THEN 'masked' ELSE NULL END AS role
                    FROM assets a JOIN runs r ON r.run_id = a.run_id
                    UNION ALL
                    SELECT v.asset_id, v.run_id, v.filename, v.sha256, v.role
                    FROM output_variants v JOIN assets a ON a.run_id = v.run_id;
                """
            )
            self._recover(db)

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def reserve(
        self, origin: str, sender: str, message_id: str, payload: dict, *, source=None, mask=None, template=None,
        references=None, previous_run_id=None, prompt_override=None,
    ) -> tuple[dict, bool]:
        run_id = f"run_{uuid4().hex}"
        with self._connection() as db:
            result = db.execute(
                """
                INSERT INTO runs (run_id, origin, sender, message_id, created_at, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (origin, sender, message_id) DO NOTHING
                """,
                (
                    run_id, origin, sender, message_id,
                    datetime.now(timezone.utc).isoformat(), json.dumps(payload, ensure_ascii=False),
                ),
            )
            if result.rowcount and previous_run_id is not None:
                db.execute("INSERT INTO rerolls (run_id, previous_run_id) VALUES (?, ?)", (run_id, previous_run_id))
                overrides = {"seed": payload["parameters"]["seed"]} if prompt_override is None else {"prompt": prompt_override}
                db.execute(
                    """INSERT INTO run_templates (run_id, owner, name, version, variables, overrides)
                       SELECT ?, owner, name, version, variables, json_patch(overrides, ?)
                       FROM run_templates WHERE run_id = ?""",
                    (run_id, json.dumps(overrides, ensure_ascii=False), previous_run_id),
                )
            if result.rowcount and template is not None:
                db.execute(
                    "INSERT INTO run_templates VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, template["owner"], template["name"], template["version"],
                     json.dumps(template["variables"], ensure_ascii=False), json.dumps(template["overrides"], ensure_ascii=False)),
                )
            if result.rowcount and references:
                for role, image in references.items():
                    if image.parent_run_id is None:
                        self._archive_input(image)
                    db.execute(
                        """INSERT INTO run_references
                           (run_id, role, asset_id, parent_run_id, message_id, sha256, filename, mime_type)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (run_id, role, image.asset_id, image.parent_run_id, image.message_id,
                         image.sha256, image.filename, image.mime_type),
                    )
            if result.rowcount and source is not None:
                self._save_source(db, run_id, source)
                if payload.get("action") == "upscale":
                    db.execute("INSERT INTO upscale_sizes (run_id, input_width, input_height) VALUES (?, ?, ?)",
                               (run_id, *source.display_size))
                if mask is not None:
                    self._archive_input(mask)
                    db.execute(
                        """INSERT INTO edit_masks (run_id, asset_id, message_id, sha256, filename, mime_type)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (run_id, mask.asset_id, mask.message_id, mask.sha256, mask.filename, mask.mime_type),
                    )
            row = db.execute(
                _RECORDS + " WHERE r.origin = ? AND r.sender = ? AND r.message_id = ?",
                (origin, sender, message_id),
            ).fetchone()
            return _record(row), result.rowcount == 1

    def _archive_input(self, image):
        path = self.images / image.filename
        if not path.exists():
            temporary = path.with_suffix(".part")
            with temporary.open("wb") as stream:
                stream.write(image.original)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)

    def _save_source(self, db, run_id, source):
        if source.parent_run_id is None:
            self._archive_input(source)
        db.execute(
            """INSERT INTO edit_sources
               (run_id, asset_id, parent_run_id, message_id, sha256, filename, mime_type)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, source.asset_id, source.parent_run_id, source.message_id,
             source.sha256, source.filename, source.mime_type),
        )

    def get_source(self, run_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM edit_sources WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_references(self, run_id: str) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT role, asset_id, parent_run_id, message_id, sha256, mime_type, filename FROM run_references
                   WHERE run_id = ? ORDER BY role""", (run_id,),
            )
            return [dict(row) for row in rows]

    def get_mask(self, run_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM edit_masks WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row is not None else None

    def find_input(self, asset_id: str, origin: str, sender: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(
                """SELECT s.* FROM input_sources AS s JOIN runs AS r ON r.run_id = s.run_id
                   WHERE s.asset_id = ? AND r.origin = ? AND r.sender = ? ORDER BY r.rowid LIMIT 1""",
                (asset_id, origin, sender),
            ).fetchone()
            return dict(row) if row is not None else None

    def find_masked_cutout(self, digest: str, origin: str, sender: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(
                """SELECT r.run_id, a.asset_id, a.sha256 FROM runs r
                   JOIN edit_sources s ON s.run_id = r.run_id JOIN assets a ON a.run_id = r.run_id
                   WHERE s.sha256 = ? AND r.origin = ? AND r.sender = ? AND r.status = 'succeeded'
                     AND json_extract(r.payload, '$.action') = 'bg-removal'
                   ORDER BY r.rowid DESC LIMIT 1""", (digest, origin, sender),
            ).fetchone()
            return dict(row) if row else None

    def find_outputs(self, digest: str, origin: str, sender: str) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                _OUTPUT_RECORDS + " WHERE a.sha256 = ? AND r.origin = ? AND r.sender = ? LIMIT 2",
                (digest, origin, sender),
            )
            return [_record(row) for row in rows]

    def get_for_message(self, origin: str, sender: str, message_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(
                _RECORDS + " WHERE r.origin = ? AND r.sender = ? AND r.message_id = ?",
                (origin, sender, message_id),
            ).fetchone()
            return _record(row) if row is not None else None

    def complete(self, run_id: str, png: bytes, *, variants=None) -> dict:
        digest = hashlib.sha256(png).hexdigest()
        # Commit the expected digest first so recovery can distinguish a complete
        # temporary file from bytes interrupted in the middle of a write.
        with self._connection() as db:
            accepted = db.execute(
                """
                UPDATE runs SET expected_sha256 = ?
                WHERE run_id = ? AND status IN ('pending', 'storage_failed')
                  AND (expected_sha256 IS NULL OR expected_sha256 = ?)
                """,
                (digest, run_id, digest),
            )
            if not accepted.rowcount:
                existing = db.execute(_RECORDS + " WHERE r.run_id = ?", (run_id,)).fetchone()
                if existing is None:
                    raise KeyError(run_id)
                if existing["status"] == "succeeded" and existing["sha256"] == digest:
                    return _record(existing)
                raise ValueError("Record cannot accept this output")
            # Commit variant files and their index before the primary becomes recoverable.
            # run_outputs exposes them only when the primary asset has been committed.
            for role, data in (variants or {}).items():
                if role not in ("generated", "blend"):
                    raise ValueError("Unexpected cutout variant")
                path = self.images / f"{run_id}_{role}.png"
                variant_digest = hashlib.sha256(data).hexdigest()
                old = db.execute("SELECT sha256 FROM output_variants WHERE run_id = ? AND role = ?",
                                 (run_id, role)).fetchone()
                if old and old["sha256"] != variant_digest:
                    raise ValueError("Record cannot accept a different variant")
                self._write_output(path, data)
                db.execute("""INSERT INTO output_variants (run_id, role, asset_id, filename, sha256)
                              VALUES (?, ?, ?, ?, ?) ON CONFLICT(run_id, role) DO NOTHING""",
                           (run_id, role, f"img_{uuid4().hex}", path.name, variant_digest))

        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(_RECORDS + " WHERE r.run_id = ?", (run_id,)).fetchone()
            if row["status"] == "succeeded":
                return _record(row)
            if row["status"] not in ("pending", "storage_failed"):
                raise ValueError("Record cannot accept this output")
            final = self.images / f"{run_id}.png"
            self._write_output(final, png)
            self._save_asset(db, run_id, final, digest)
            return _record(db.execute(_RECORDS + " WHERE r.run_id = ?", (run_id,)).fetchone())

    @staticmethod
    def _write_output(path, data):
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def _save_asset(self, db: sqlite3.Connection, run_id: str, path: Path, digest: str):
        db.execute(
            "INSERT INTO assets (asset_id, run_id, filename, sha256) VALUES (?, ?, ?, ?)",
            (f"img_{uuid4().hex}", run_id, path.name, digest),
        )
        if db.execute("SELECT 1 FROM upscale_sizes WHERE run_id = ?", (run_id,)).fetchone():
            with Image.open(path, formats=["PNG"]) as image:
                db.execute("UPDATE upscale_sizes SET output_width = ?, output_height = ? WHERE run_id = ?",
                           (*image.size, run_id))
        db.execute("UPDATE runs SET status = 'succeeded', error = NULL WHERE run_id = ?", (run_id,))

    def _recover(self, db: sqlite3.Connection):
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            "SELECT run_id, status, expected_sha256 FROM runs WHERE status IN ('pending', 'storage_failed')"
        ).fetchall()
        for row in rows:
            run_id = row["run_id"]
            digest = row["expected_sha256"]
            if digest is None:
                if row["status"] == "pending":
                    db.execute(
                        "UPDATE runs SET status = 'unknown', error = ? WHERE run_id = ?",
                        ("插件重启，上游请求结果未知。", run_id),
                    )
                continue
            final = self.images / f"{run_id}.png"
            candidate = final if final.is_file() else final.with_suffix(".part")
            try:
                if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
                    error = "本地图片不完整，未能恢复。"
                else:
                    if candidate != final:
                        os.replace(candidate, final)
                    self._save_asset(db, run_id, final, digest)
                    continue
            except OSError as exc:
                error = f"恢复图片失败 ({type(exc).__name__})。"
            db.execute(
                "UPDATE runs SET status = 'storage_failed', error = ? WHERE run_id = ?",
                (error, run_id),
            )

    def fail(self, run_id: str, status: str, error: str):
        if status not in ("failed", "unknown", "storage_failed"):
            raise ValueError("Invalid failure status")
        with self._connection() as db:
            db.execute(
                "UPDATE runs SET status = ?, error = ? WHERE run_id = ? AND status = 'pending'",
                (status, error, run_id),
            )

    def mark_delivery(self, run_id: str, status: str):
        if status not in ("sent", "failed"):
            raise ValueError("Invalid delivery status")
        with self._connection() as db:
            db.execute(
                "UPDATE runs SET delivery = ? WHERE run_id = ? AND status = 'succeeded'",
                (status, run_id),
            )

    def get(self, run_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(_RECORDS + " WHERE r.run_id = ?", (run_id,)).fetchone()
            return _record(row) if row is not None else None

    def get_by_asset(self, asset_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(_OUTPUT_RECORDS + " WHERE a.asset_id = ?", (asset_id,)).fetchone()
            return _record(row) if row is not None else None

    def list_recent(self, limit: int = 20, offset: int = 0) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(_RECORDS + " ORDER BY r.rowid DESC LIMIT ? OFFSET ?", (limit, offset))
            return [_record(row) for row in rows]

    def list_run_cards(self, limit: int, offset: int) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT r.run_id, r.created_at, r.status, r.delivery, a.asset_id, a.filename, a.sha256,
                          json_extract(r.payload, '$.action') AS action,
                          substr(coalesce(json_extract(r.payload, '$.input'),
                                          json_extract(r.payload, '$.prompt'), ''), 1, 160) AS prompt
                   FROM runs r LEFT JOIN assets a ON a.run_id = r.run_id
                   ORDER BY r.rowid DESC LIMIT ? OFFSET ?""", (limit, offset),
            )
            return [dict(row) for row in rows]

    def upscale_geometry(self, run_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM upscale_sizes WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def list_gallery(self, kind: str, day: str, limit: int, offset: int) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                _GALLERY + """ WHERE (? = '' OR kind = ?) AND (? = '' OR substr(created_at, 1, 10) = ?)
                               ORDER BY seq DESC, asset_id ASC LIMIT ? OFFSET ?""",
                (kind, kind, day, day, limit, offset),
            )
            return [dict(row) for row in rows]

    def gallery_asset(self, asset_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(_GALLERY + " WHERE asset_id = ?", (asset_id,)).fetchone()
            return dict(row) if row else None

    def derived_runs(self, asset_id: str) -> list[str]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT r.run_id FROM runs r JOIN assets a ON a.run_id = r.run_id
                   WHERE r.run_id IN (SELECT run_id FROM input_sources WHERE asset_id = ?
                                      UNION ALL SELECT run_id FROM edit_masks WHERE asset_id = ?)
                   ORDER BY r.rowid DESC""",
                (asset_id, asset_id),
            )
            return [row["run_id"] for row in rows]

    def list_templates(self, owner, include_archived=False):
        with self._connection() as db:
            rows = db.execute(
                """SELECT name, version, archived FROM templates
                   WHERE owner = ? AND (archived = 0 OR ?) ORDER BY name""",
                (owner, include_archived),
            )
            return [dict(row) for row in rows]

    def template_version(self, owner, name, version=0):
        with self._connection() as db:
            row = db.execute(
                """SELECT v.*, t.archived, t.version AS latest_version FROM templates t JOIN template_versions v USING (owner, name)
                   WHERE t.owner = ? AND t.name = ? AND v.version = CASE WHEN ? = 0 THEN t.version ELSE ? END""",
                (owner, name, version, version),
            ).fetchone()
        if row is None:
            return None
        return {**dict(row), "body": json.loads(row["body"])}

    def save_template(self, owner, name, expected, body, source_run_id):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version, archived FROM templates WHERE owner = ? AND name = ?",
                             (owner, name)).fetchone()
            if row is None:
                if expected:
                    raise ValueError("模板不存在，请刷新。")
                db.execute("INSERT INTO templates (owner, name, version) VALUES (?, ?, 1)", (owner, name))
            else:
                if not expected:
                    raise ValueError("已有同名模板，请使用新名称。")
                if expected != row["version"] or row["archived"]:
                    raise ValueError("模板已更新或归档，请刷新后再编辑。")
                db.execute("UPDATE templates SET version = ? WHERE owner = ? AND name = ?",
                           (expected + 1, owner, name))
            db.execute("INSERT INTO template_versions VALUES (?, ?, ?, ?, ?, ?)",
                       (owner, name, expected + 1, json.dumps(body, ensure_ascii=False),
                        source_run_id, datetime.now(timezone.utc).isoformat()))
        return expected + 1

    def archive_template(self, owner, name, expected):
        with self._connection() as db:
            changed = db.execute("UPDATE templates SET archived = 1 WHERE owner = ? AND name = ? AND version = ?",
                                 (owner, name, expected))
            if not changed.rowcount:
                raise ValueError("模板不存在或已更新，请刷新。")

    def run_template(self, run_id):
        with self._connection() as db:
            row = db.execute(
                """SELECT t.name, t.version, t.variables, t.overrides, v.body, v.source_run_id
                   FROM run_templates t JOIN template_versions v USING (owner, name, version)
                   WHERE t.run_id = ?""", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return {**dict(row), **{k: json.loads(row[k]) for k in ("variables", "overrides", "body")}}

    def outputs(self, run_id: str) -> list[dict]:
        with self._connection() as db:
            rows = db.execute("""SELECT role, asset_id, sha256 FROM run_outputs WHERE run_id = ?
                                 ORDER BY CASE role WHEN 'masked' THEN 0 WHEN 'generated' THEN 1 ELSE 2 END""",
                              (run_id,))
            return [dict(row) for row in rows]

    def image_path(self, run_id: str, asset_id: str | None = None) -> Path:
        with self._connection() as db:
            if asset_id is None:
                row = db.execute("SELECT filename FROM assets WHERE run_id = ?", (run_id,)).fetchone()
            else:
                row = db.execute("SELECT filename FROM run_outputs WHERE run_id = ? AND asset_id = ?",
                                 (run_id, asset_id)).fetchone()
        if row is None:
            raise FileNotFoundError(run_id)
        path = self.images / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(run_id)
        return path

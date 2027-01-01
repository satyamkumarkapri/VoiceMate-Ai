"""Explicit development-only SQLite document store fallback.

IMPORTANT:
- MongoDB (Atlas or local mongod) is the PRIMARY system of record.
- This module is ONLY used when MongoDB is unreachable AND APP_ENV != 'production'
  AND DEV_LOCAL_STORE_FALLBACK=true.
- Health endpoints explicitly report `active_backend: 'local_sqlite_dev_fallback'`
  and never claim MongoDB is healthy when this fallback is active.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return {"__voicemate_dt__": obj.isoformat()}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_hook(obj: dict) -> Any:
    if "__voicemate_dt__" in obj and len(obj) == 1:
        return datetime.fromisoformat(obj["__voicemate_dt__"])
    return obj


def _dumps(doc: dict) -> str:
    return json.dumps(doc, default=_json_default)


def _loads(raw: str) -> dict:
    return json.loads(raw, object_hook=_json_hook)


def _match_condition(value: Any, cond: Any) -> bool:
    if isinstance(cond, dict):
        if "$regex" in cond:
            pattern = str(cond["$regex"])
            flags = re.IGNORECASE if "i" in str(cond.get("$options", "")) else 0
            try:
                return re.search(pattern, str(value or ""), flags) is not None
            except re.error:
                return False
        if "$in" in cond:
            return value in cond["$in"]
        if "$ne" in cond:
            return value != cond["$ne"]
        return value == cond
    return value == cond


def _matches_filter(doc: dict, filt: Optional[Dict[str, Any]]) -> bool:
    if not filt:
        return True
    for k, cond in filt.items():
        if k == "$or" and isinstance(cond, list):
            if not any(_matches_filter(doc, sub) for sub in cond):
                return False
            continue
        cur: Any = doc
        for part in k.split("."):
            if isinstance(cur, dict):
                cur = cur.get(part)
            else:
                cur = None
                break
        if not _match_condition(cur, cond):
            return False
    return True


def _apply_update(doc: dict, update: Dict[str, Any], is_insert: bool = False) -> dict:
    out = copy.deepcopy(doc)
    if "$setOnInsert" in update and is_insert:
        for k, v in update["$setOnInsert"].items():
            out[k] = copy.deepcopy(v)
    if "$set" in update:
        for k, v in update["$set"].items():
            out[k] = copy.deepcopy(v)
    if "$inc" in update:
        for k, v in update["$inc"].items():
            out[k] = (out.get(k) or 0) + v
    return out


class _SortKey:
    def __init__(self, val: Any, direction: int) -> None:
        self.val = val
        self.direction = direction

    def _norm(self, x: Any) -> Tuple[int, Any]:
        if x is None:
            return (0, "")
        if isinstance(x, bool):
            return (1, int(x))
        if isinstance(x, (int, float)):
            return (2, x)
        if isinstance(x, datetime):
            dt = x if x.tzinfo else x.replace(tzinfo=timezone.utc)
            return (3, dt.timestamp())
        return (4, str(x))

    def __lt__(self, other: "_SortKey") -> bool:
        a = self._norm(self.val)
        b = self._norm(other.val)
        return (a < b) if self.direction >= 0 else (a > b)


class _UpdateResult:
    def __init__(self, matched_count: int, modified_count: int, upserted_id: Optional[str] = None) -> None:
        self.matched_count = matched_count
        self.modified_count = modified_count
        self.upserted_id = upserted_id


class _DeleteResult:
    def __init__(self, deleted_count: int) -> None:
        self.deleted_count = deleted_count


class _InsertResult:
    def __init__(self, inserted_id: Any) -> None:
        self.inserted_id = inserted_id


class LocalSQLiteCursor:
    def __init__(self, docs: List[dict]) -> None:
        self._docs = docs

    def sort(self, key_or_list: Any, direction: int = 1) -> "LocalSQLiteCursor":
        if isinstance(key_or_list, str):
            specs = [(key_or_list, direction)]
        else:
            specs = list(key_or_list)
        self._docs.sort(
            key=lambda d: tuple(_SortKey(d.get(k), dir_) for k, dir_ in specs)
        )
        return self

    def limit(self, n: int) -> "LocalSQLiteCursor":
        if n > 0:
            self._docs = self._docs[:n]
        return self

    def __aiter__(self):
        self._iter_idx = 0
        return self

    async def __anext__(self) -> dict:
        if self._iter_idx >= len(self._docs):
            raise StopAsyncIteration
        item = self._docs[self._iter_idx]
        self._iter_idx += 1
        return item


class LocalSQLiteCollection:
    def __init__(self, db: "LocalSQLiteDatabase", name: str) -> None:
        self._db = db
        self.name = name

    def _all_docs(self) -> List[dict]:
        with self._db._lock:
            cur = self._db._conn.execute(
                "SELECT doc_json FROM documents WHERE collection = ?", (self.name,)
            )
            return [_loads(row[0]) for row in cur.fetchall()]

    async def create_index(self, *args: Any, **kwargs: Any) -> str:
        return "local_idx"

    async def find_one(self, filt: Optional[Dict[str, Any]] = None) -> Optional[dict]:
        for doc in self._all_docs():
            if _matches_filter(doc, filt):
                return doc
        return None

    def find(self, filt: Optional[Dict[str, Any]] = None) -> LocalSQLiteCursor:
        matched = [d for d in self._all_docs() if _matches_filter(d, filt)]
        return LocalSQLiteCursor(matched)

    async def insert_one(self, doc: dict) -> _InsertResult:
        item = copy.deepcopy(doc)
        doc_id = str(item.setdefault("_id", str(uuid.uuid4())))
        with self._db._lock:
            self._db._conn.execute(
                "INSERT INTO documents (collection, doc_id, doc_json) VALUES (?, ?, ?)",
                (self.name, doc_id, _dumps(item)),
            )
            self._db._conn.commit()
        return _InsertResult(doc_id)

    async def update_one(
        self, filt: Dict[str, Any], update: Dict[str, Any], upsert: bool = False
    ) -> _UpdateResult:
        for doc in self._all_docs():
            if _matches_filter(doc, filt):
                updated = _apply_update(doc, update, is_insert=False)
                doc_id = str(updated.get("_id", doc.get("_id")))
                with self._db._lock:
                    self._db._conn.execute(
                        "UPDATE documents SET doc_json = ? WHERE collection = ? AND doc_id = ?",
                        (_dumps(updated), self.name, doc_id),
                    )
                    self._db._conn.commit()
                return _UpdateResult(matched_count=1, modified_count=1)
        if upsert:
            base = {k: v for k, v in filt.items() if not isinstance(v, dict) and not k.startswith("$")}
            created = _apply_update(base, update, is_insert=True)
            res = await self.insert_one(created)
            return _UpdateResult(matched_count=0, modified_count=0, upserted_id=str(res.inserted_id))
        return _UpdateResult(matched_count=0, modified_count=0)

    async def delete_one(self, filt: Dict[str, Any]) -> _DeleteResult:
        for doc in self._all_docs():
            if _matches_filter(doc, filt):
                doc_id = str(doc.get("_id"))
                with self._db._lock:
                    self._db._conn.execute(
                        "DELETE FROM documents WHERE collection = ? AND doc_id = ?",
                        (self.name, doc_id),
                    )
                    self._db._conn.commit()
                return _DeleteResult(1)
        return _DeleteResult(0)

    async def delete_many(self, filt: Dict[str, Any]) -> _DeleteResult:
        deleted = 0
        for doc in self._all_docs():
            if _matches_filter(doc, filt):
                doc_id = str(doc.get("_id"))
                with self._db._lock:
                    self._db._conn.execute(
                        "DELETE FROM documents WHERE collection = ? AND doc_id = ?",
                        (self.name, doc_id),
                    )
                    deleted += 1
        if deleted:
            with self._db._lock:
                self._db._conn.commit()
        return _DeleteResult(deleted)

    async def count_documents(self, filt: Optional[Dict[str, Any]] = None) -> int:
        return sum(1 for d in self._all_docs() if _matches_filter(d, filt))


class LocalSQLiteDatabase:
    """Explicit dev-only SQLite store mirroring minimal async collection API."""

    is_local_fallback = True
    backend_name = "local_sqlite_dev_fallback"

    def __init__(self, path: str) -> None:
        self.path = path
        self.name = f"sqlite:{os.path.basename(path)}"
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                collection TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                doc_json TEXT NOT NULL,
                PRIMARY KEY (collection, doc_id)
            )
            """
        )
        self._conn.commit()
        self._collections: Dict[str, LocalSQLiteCollection] = {}

    def __getitem__(self, name: str) -> LocalSQLiteCollection:
        if name not in self._collections:
            self._collections[name] = LocalSQLiteCollection(self, name)
        return self._collections[name]

    async def list_collection_names(self) -> List[str]:
        with self._lock:
            cur = self._conn.execute("SELECT DISTINCT collection FROM documents")
            return sorted(row[0] for row in cur.fetchall())

    async def create_collection(self, name: str) -> LocalSQLiteCollection:
        return self[name]

    async def command(self, cmd: str) -> dict:
        if cmd == "ping":
            return {"ok": 1, "backend": self.backend_name}
        raise ValueError(f"Unsupported command in dev SQLite fallback: {cmd}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_fallback_instances: Dict[str, LocalSQLiteDatabase] = {}


def get_local_dev_database(path: str) -> LocalSQLiteDatabase:
    abs_path = os.path.abspath(path)
    if abs_path not in _fallback_instances:
        _fallback_instances[abs_path] = LocalSQLiteDatabase(abs_path)
    return _fallback_instances[abs_path]


def reset_local_dev_database(path: str) -> None:
    abs_path = os.path.abspath(path)
    db = _fallback_instances.pop(abs_path, None)
    if db is not None:
        db.close()

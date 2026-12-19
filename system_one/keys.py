"""Lightweight SQLite API key store for self-serve One For All (OFA) accounts."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class APIKeyStore:
    """Thread-safe SQLite store for hashed user API keys with daily request quotas."""

    def __init__(self, db_path: str | Path, max_keys_per_account: int = 5):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_keys_per_account = max_keys_per_account
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    email TEXT,
                    name TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    key_hash TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    revoked_at TEXT,
                    daily_limit INTEGER NOT NULL DEFAULT 500,
                    daily_date TEXT,
                    daily_count INTEGER NOT NULL DEFAULT 0,
                    total_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_account ON api_keys(account_id)")
            conn.commit()

    def create_key(
        self,
        account_id: str,
        email: str | None,
        name: str,
        daily_limit: int = 500,
    ) -> dict[str, Any]:
        clean_name = (name or "Default key").strip()[:64] or "Default key"
        with self._lock, self._connect() as conn:
            active_n = conn.execute(
                "SELECT COUNT(*) FROM api_keys WHERE account_id = ? AND revoked_at IS NULL",
                (account_id,),
            ).fetchone()[0]
            if active_n >= self.max_keys_per_account:
                raise ValueError(f"Maximum of {self.max_keys_per_account} active API keys per account reached.")

            raw = "ofa_usr_" + secrets.token_hex(24)
            key_id = str(uuid.uuid4())
            prefix = raw[:16] + "..."
            now = _utc_now_iso()
            today = _utc_today()
            conn.execute(
                """
                INSERT INTO api_keys (
                    id, account_id, email, name, prefix, key_hash,
                    created_at, daily_limit, daily_date, daily_count, total_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
                """,
                (key_id, account_id, email or "", clean_name, prefix, _hash_key(raw), now, int(daily_limit), today),
            )
            conn.commit()
        return {
            "id": key_id,
            "name": clean_name,
            "prefix": prefix,
            "api_key": raw,
            "created_at": now,
            "daily_limit": int(daily_limit),
            "daily_count": 0,
            "total_count": 0,
        }

    def list_keys(self, account_id: str) -> list[dict[str, Any]]:
        today = _utc_today()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, prefix, created_at, daily_limit, daily_date, daily_count, total_count
                FROM api_keys
                WHERE account_id = ? AND revoked_at IS NULL
                ORDER BY created_at DESC
                """,
                (account_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            dc = int(r["daily_count"]) if r["daily_date"] == today else 0
            out.append({
                "id": r["id"],
                "name": r["name"],
                "prefix": r["prefix"],
                "created_at": r["created_at"],
                "daily_limit": int(r["daily_limit"]),
                "daily_count": dc,
                "total_count": int(r["total_count"]),
            })
        return out

    def revoke_key(self, account_id: str, key_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND account_id = ? AND revoked_at IS NULL",
                (_utc_now_iso(), key_id, account_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def verify_and_count(self, raw_token: str) -> tuple[bool, str | None]:
        """Validate a bearer token and atomically increment its daily counter.

        Returns `(True, None)` when authorized, `(False, "rate_limited")` when daily
        quota is exhausted, or `(False, "invalid")` when unknown/revoked.
        """
        if not raw_token:
            return False, "invalid"
        kh = _hash_key(raw_token)
        today = _utc_today()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, daily_limit, daily_date, daily_count, total_count FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (kh,),
            ).fetchone()
            if row is None:
                return False, "invalid"
            dc = int(row["daily_count"]) if row["daily_date"] == today else 0
            limit = int(row["daily_limit"])
            if dc >= limit:
                return False, "rate_limited"
            conn.execute(
                "UPDATE api_keys SET daily_date = ?, daily_count = ?, total_count = total_count + 1 WHERE id = ?",
                (today, dc + 1, row["id"]),
            )
            conn.commit()
            return True, None

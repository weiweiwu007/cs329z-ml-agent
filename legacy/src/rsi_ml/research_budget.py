"""Conservative, shared V2 API reservations backed by durable SQLite transactions.

This is a project spending guard at a frozen price card, not a provider billing
guarantee. Unknown or interrupted requests retain their full reservations.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path

from .agents import BudgetExceeded, ProviderUnavailable

PRICING = {
    "version": "openrouter-gpt6-luna-20261119",
    "model": "openrouter/openai/gpt-6-luna",
    "input_usd_per_million_tokens": 0.10,
    "output_usd_per_million_tokens": 0.50,
    "request_overhead_token_bound": 1024,
    "source": "https://openrouter.ai/openai/gpt-6-luna",
    "limitation": "Frozen rates; not a guarantee if provider pricing or token accounting changes.",
}
MICRO_USD = 1_000_000


class SharedBudgetExceeded(BudgetExceeded):
    """The shared project ceiling cannot admit another conservative reservation."""


class BudgetLedgerUnavailable(ProviderUnavailable):
    """The dollar guard cannot safely establish or reconcile spending; pause."""


def _dollars(value: object) -> int:
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount < 0:
            raise ValueError
        return int((amount * MICRO_USD).to_integral_value(rounding=ROUND_CEILING))
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        raise BudgetLedgerUnavailable(
            "API budget amounts must be finite nonnegative dollars."
        ) from None


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("ascii")).hexdigest()


class ResearchBudget:
    """One SQLite ledger shared by every V2 process, with integer-dollar accounting."""

    price_card = PRICING

    def __init__(self, path: str | Path, *, max_usd: object, run_id: str):
        self.path = Path(path).expanduser().resolve()
        self.max_microusd = _dollars(max_usd)
        if self.max_microusd <= 0 or not isinstance(run_id, str) or not run_id.strip():
            raise BudgetLedgerUnavailable(
                "A positive API budget and explicit RSI_RUN_ID are required."
            )
        self.run_id = run_id
        self.protocol = {"schema": 1, "max_microusd": self.max_microusd, "pricing": self.price_card}
        self.protocol_hash = _hash(self.protocol)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._transaction() as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                db.execute("""CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, role TEXT NOT NULL,
                    bound_microusd INTEGER NOT NULL, charged_microusd INTEGER NOT NULL,
                    actual_microusd INTEGER, status TEXT NOT NULL, details TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL,
                    previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL)""")
                existing = db.execute(
                    "SELECT value FROM metadata WHERE key='protocol_hash'"
                ).fetchone()
                if existing is None:
                    if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
                        raise BudgetLedgerUnavailable("Budget ledger has requests but no protocol.")
                    for key, value in {
                        "protocol_hash": self.protocol_hash,
                        "protocol": _canonical(self.protocol),
                        "current_total_microusd": "0",
                        "current_hash": "0" * 64,
                    }.items():
                        db.execute("INSERT INTO metadata VALUES (?, ?)", (key, value))
                    self._event(db, "initialize", None, {})
                elif existing[0] != self.protocol_hash:
                    raise BudgetLedgerUnavailable(
                        "Budget ledger ceiling or frozen pricing differs from this run."
                    )
                self._checked_total(db)
        except (OSError, sqlite3.Error):
            raise BudgetLedgerUnavailable(
                "Cannot initialize the shared API budget ledger."
            ) from None

    @classmethod
    def from_env(cls) -> ResearchBudget | None:
        path = os.getenv("RSI_BUDGET_LEDGER")
        maximum = os.getenv("RSI_MAX_API_USD")
        if not path and not maximum:
            return None
        if not path or not maximum:
            raise BudgetLedgerUnavailable("Set both RSI_BUDGET_LEDGER and RSI_MAX_API_USD.")
        return cls(path, max_usd=maximum, run_id=os.getenv("RSI_RUN_ID", ""))

    @property
    def metadata(self) -> dict:
        return {
            "enabled": True,
            "ledger": str(self.path),
            "max_usd": self.max_microusd / MICRO_USD,
            "protocol_hash": self.protocol_hash,
            "pricing": dict(self.price_card),
        }

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=30000")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        except (OSError, sqlite3.Error, ValueError, TypeError):
            if db is not None and db.in_transaction:
                db.rollback()
            raise BudgetLedgerUnavailable(
                "Shared API budget ledger transaction failed; no new request admitted."
            ) from None
        except BaseException:
            if db is not None and db.in_transaction:
                db.rollback()
            raise
        finally:
            if db is not None:
                db.close()

    def _checked_total(self, db: sqlite3.Connection) -> int:
        actual = db.execute("SELECT COALESCE(SUM(charged_microusd), 0) FROM requests").fetchone()[0]
        stored = db.execute(
            "SELECT value FROM metadata WHERE key='current_total_microusd'"
        ).fetchone()
        if stored is None or str(actual) != stored[0]:
            raise BudgetLedgerUnavailable("Shared API budget ledger total is inconsistent.")
        return actual

    def _event(
        self, db: sqlite3.Connection, action: str, request_id: str | None, details: dict
    ) -> dict:
        total = db.execute("SELECT COALESCE(SUM(charged_microusd), 0) FROM requests").fetchone()[0]
        previous = db.execute("SELECT value FROM metadata WHERE key='current_hash'").fetchone()[0]
        event = {
            "action": action,
            "request_id": request_id,
            "run_id": self.run_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "current_total_microusd": total,
            "protocol_hash": self.protocol_hash,
            "details": details,
        }
        event_hash = _hash({"previous_hash": previous, "event": event})
        db.execute(
            "INSERT INTO events(payload, previous_hash, event_hash) VALUES (?, ?, ?)",
            (_canonical(event), previous, event_hash),
        )
        db.execute("UPDATE metadata SET value=? WHERE key='current_hash'", (event_hash,))
        db.execute("UPDATE metadata SET value=? WHERE key='current_total_microusd'", (str(total),))
        return {**event, "event_hash": event_hash}

    def reserve(
        self,
        *,
        model: str,
        max_context_chars: int,
        max_output_tokens: int,
        max_transient_retries: int,
        role: str,
    ) -> str:
        if model != self.price_card["model"]:
            raise BudgetLedgerUnavailable(
                "Shared API guard has no frozen price card for this model."
            )
        values = (max_context_chars, max_output_tokens, max_transient_retries)
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values):
            raise BudgetLedgerUnavailable(
                "API reservation requires nonnegative integer request bounds."
            )
        if max_context_chars == 0 or max_output_tokens == 0:
            raise BudgetLedgerUnavailable(
                "API reservation requires positive context and output bounds."
            )
        # ASCII JSON length bounds content bytes/tokens conservatively; the extra
        # allowance covers role delimiters and provider chat formatting. Every
        # allowed retry is reserved because failed requests can have unknown cost.
        inputs = max_context_chars + self.price_card["request_overhead_token_bound"]
        attempts = max_transient_retries + 1
        # USD per million tokens is numerically micro-USD per token. Decimal
        # preserves the frozen fractional rates. Round each possible request up
        # before multiplying by attempts to cover independent billing rounding;
        # SQLite receives only integer microdollars, never binary floats.
        per_attempt = Decimal(inputs) * Decimal(str(self.price_card["input_usd_per_million_tokens"]))
        per_attempt += Decimal(max_output_tokens) * Decimal(
            str(self.price_card["output_usd_per_million_tokens"])
        )
        per_attempt_bound = int(per_attempt.to_integral_value(rounding=ROUND_CEILING))
        bound = per_attempt_bound * attempts
        details = {
            "model": model,
            "max_context_chars": max_context_chars,
            "input_token_bound": inputs,
            "output_token_bound": max_output_tokens,
            "attempt_bound": attempts,
            "per_attempt_microusd": per_attempt_bound,
            "per_attempt_microusd_exact": str(per_attempt),
            "reservation_rounding": "ceiling per attempt before retry multiplication",
        }
        request_id = uuid.uuid4().hex
        timestamp = datetime.now(UTC).isoformat()
        with self._transaction() as db:
            total = self._checked_total(db)
            if db.execute("SELECT 1 FROM requests WHERE status='over_bound' LIMIT 1").fetchone():
                raise BudgetLedgerUnavailable(
                    "A provider charge exceeded its bound; shared API guard requires review."
                )
            if total + bound > self.max_microusd:
                raise SharedBudgetExceeded(
                    "Shared project API dollar ceiling cannot admit the next request "
                    f"(charged/reserved ${total / MICRO_USD:.6f}, "
                    f"required ${bound / MICRO_USD:.6f}, ceiling ${self.max_microusd / MICRO_USD:.6f})."
                )
            db.execute(
                "INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    self.run_id,
                    role,
                    bound,
                    bound,
                    None,
                    "pending",
                    _canonical(details),
                    timestamp,
                    timestamp,
                ),
            )
            self._event(db, "reserve", request_id, {**details, "bound_microusd": bound})
        return request_id

    def reconcile(self, request_id: str, actual_usd: float | None, *, reason: str) -> dict:
        # A missing receipt does not authorize a refund, including after a crash.
        actual = None if actual_usd is None else _dollars(actual_usd)
        exceeded = False
        with self._transaction() as db:
            self._checked_total(db)
            row = db.execute("SELECT * FROM requests WHERE request_id=?", (request_id,)).fetchone()
            if row is None or row["run_id"] != self.run_id:
                raise BudgetLedgerUnavailable("API reservation does not belong to this run.")
            if row["status"] in {"settled", "over_bound"}:
                if actual != row["actual_microusd"]:
                    raise BudgetLedgerUnavailable(
                        "API reservation already has a different settled charge."
                    )
                return dict(row)
            status = "uncertain" if actual is None else "settled"
            charged = row["bound_microusd"] if actual is None else actual
            if actual is not None and actual > row["bound_microusd"]:
                status = "over_bound"
                exceeded = True
            db.execute(
                """UPDATE requests SET charged_microusd=?, actual_microusd=?,
                       status=?, updated_at=? WHERE request_id=?""",
                (charged, actual, status, datetime.now(UTC).isoformat(), request_id),
            )
            event = self._event(
                db,
                "reconcile",
                request_id,
                {
                    "status": status,
                    "actual_microusd": actual,
                    "charged_microusd": charged,
                    "reason": reason,
                },
            )
        if exceeded:
            raise BudgetLedgerUnavailable(
                "Provider charge exceeded the frozen reservation bound; charge recorded, pause for review."
            )
        return event

    def snapshot(self) -> dict:
        with self._transaction() as db:
            total = self._checked_total(db)
            current_hash = db.execute(
                "SELECT value FROM metadata WHERE key='current_hash'"
            ).fetchone()[0]
            counts = {
                row[0]: row[1]
                for row in db.execute("SELECT status, COUNT(*) FROM requests GROUP BY status")
            }
            return {
                "charged_or_reserved_usd": total / MICRO_USD,
                "remaining_usd": (self.max_microusd - total) / MICRO_USD,
                "max_usd": self.max_microusd / MICRO_USD,
                "current_hash": current_hash,
                "protocol_hash": self.protocol_hash,
                "request_counts": counts,
            }


def provider_charge(entries: list[dict], *, transient_retries: int) -> float | None:
    """Use provider receipts, never a possibly stale DSPy price-table estimate."""
    if not entries or transient_retries:
        return None
    charges = []
    for entry in entries:
        data = getattr(entry.get("response"), "provider_data", None)
        usage = data.get("usage") if isinstance(data, dict) else None
        cost = usage.get("cost") if isinstance(usage, dict) else None
        if (
            not isinstance(cost, (int, float))
            or isinstance(cost, bool)
            or not math.isfinite(cost)
            or cost < 0
        ):
            return None
        charges.append(cost)
    return math.fsum(charges)

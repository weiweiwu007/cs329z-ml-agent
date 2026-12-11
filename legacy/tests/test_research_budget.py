"""Shared-dollar guard fixtures; never use an API or a training subprocess."""

import hashlib
import json
import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pytest

from rsi_ml.research_budget import (
    PRICING,
    BudgetLedgerUnavailable,
    ResearchBudget,
    SharedBudgetExceeded,
    provider_charge,
)


def reserve(budget, **updates):
    return budget.reserve(
        **{
            "model": PRICING["model"],
            "max_context_chars": 200000,
            "max_output_tokens": 16000,
            "max_transient_retries": 4,
            "role": "fixture",
            **updates,
        }
    )


def _parallel_reserve(path, run_id):
    budget = ResearchBudget(path, max_usd=0.001, run_id=run_id)
    try:
        reserve(budget, max_context_chars=1000, max_output_tokens=1000, max_transient_retries=0)
        return "reserved"
    except SharedBudgetExceeded:
        return "rejected"


def test_retry_bound_includes_initial_attempt_and_four_retries(tmp_path):
    budget = ResearchBudget(tmp_path / "budget.sqlite", max_usd=100, run_id="test")
    reserve(budget)
    snapshot = budget.snapshot()
    assert snapshot["charged_or_reserved_usd"] == pytest.approx(0.140515)
    assert snapshot["request_counts"] == {"pending": 1}
    assert budget.metadata["pricing"]["input_usd_per_million_tokens"] == 0.10


def test_known_provider_charge_refunds_unused_reservation(tmp_path):
    budget = ResearchBudget(tmp_path / "budget.sqlite", max_usd=0.16, run_id="test")
    request_id = reserve(budget)
    with pytest.raises(SharedBudgetExceeded):
        reserve(budget)
    budget.reconcile(request_id, 0.01234, reason="provider_receipts")
    assert budget.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.01234)
    # Reconciliation is idempotent, so retrying a saved boundary cannot double-refund.
    budget.reconcile(request_id, 0.01234, reason="provider_receipts")
    reserve(budget)
    assert budget.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.152855)


def test_unknown_charge_and_crash_pending_survive_reopening(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = ResearchBudget(path, max_usd=0.3, run_id="original")
    uncertain = reserve(budget)
    reserve(budget)  # Process could die here before receiving or recording a response.
    budget.reconcile(uncertain, None, reason="missing_provider_receipt")
    reopened = ResearchBudget(path, max_usd=0.3, run_id="resume")
    assert reopened.snapshot()["request_counts"] == {"pending": 1, "uncertain": 1}
    assert reopened.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.281030)
    with pytest.raises(SharedBudgetExceeded):
        reserve(reopened)
    with pytest.raises(BudgetLedgerUnavailable, match="belong"):
        reopened.reconcile(uncertain, 0, reason="not_this_run")


def test_two_processes_cannot_reserve_beyond_shared_ceiling(tmp_path):
    path = str(tmp_path / "budget.sqlite")
    # Initializing the same new ledger concurrently is intentional.
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(_parallel_reserve, path, f"worker-{i}") for i in range(2)]
        assert sorted(f.result(timeout=40) for f in futures) == ["rejected", "reserved"]
    budget = ResearchBudget(path, max_usd=0.001, run_id="inspect")
    assert budget.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.000703)


def test_fractional_token_rates_round_each_attempt_up_to_integer_microdollars(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = ResearchBudget(path, max_usd=1, run_id="test")
    reserve(budget, max_context_chars=2, max_output_tokens=1, max_transient_retries=2)
    # 1026 input tokens * 0.10 + 1 output token * 0.50 = 103.1 microdollars.
    # Round each attempt upward to 104, then reserve 3 attempts = 312.
    assert budget.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.000312)
    with sqlite3.connect(path) as db:
        row = db.execute(
            "SELECT bound_microusd, charged_microusd, typeof(bound_microusd), "
            "typeof(charged_microusd), details FROM requests"
        ).fetchone()
    assert row[:4] == (312, 312, "integer", "integer")
    details = json.loads(row[4])
    assert details["per_attempt_microusd_exact"] == "103.1"
    assert details["per_attempt_microusd"] == 104


def test_luna_cannot_reopen_or_clear_sol_ledger(tmp_path, monkeypatch):
    path = tmp_path / "budget.sqlite"
    sol_pricing = {
        **PRICING,
        "version": "openrouter-gpt6-sol-20261119",
        "model": "openrouter/openai/gpt-6-sol",
        "input_usd_per_million_tokens": 2,
        "output_usd_per_million_tokens": 10,
        "source": "https://openrouter.ai/openai/gpt-6-sol",
    }
    with monkeypatch.context() as old_protocol:
        old_protocol.setattr("rsi_ml.research_budget.PRICING", sol_pricing)
        sol = ResearchBudget(path, max_usd=100, run_id="sol-run")
        reserve(sol, model=sol_pricing["model"])
    with pytest.raises(BudgetLedgerUnavailable, match="ceiling or frozen pricing"):
        ResearchBudget(path, max_usd=100, run_id="luna-run")
    with sqlite3.connect(path) as db:
        retained = db.execute("SELECT status, charged_microusd FROM requests").fetchall()
    assert retained == [("pending", 2810240)]


def test_frozen_protocol_mismatch_or_wrong_model_refuses_request(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = ResearchBudget(path, max_usd=100, run_id="test")
    with pytest.raises(BudgetLedgerUnavailable, match="ceiling or frozen pricing"):
        ResearchBudget(path, max_usd=101, run_id="other")
    with pytest.raises(BudgetLedgerUnavailable, match="no frozen price"):
        reserve(budget, model="openrouter/unknown/changed-model")
    assert budget.snapshot()["request_counts"] == {}


def test_actual_charge_over_bound_is_recorded_and_blocks_every_process(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = ResearchBudget(path, max_usd=100, run_id="test")
    request_id = reserve(budget, max_transient_retries=0)
    with pytest.raises(BudgetLedgerUnavailable, match="exceeded"):
        budget.reconcile(request_id, 0.7, reason="provider_receipts")
    reopened = ResearchBudget(path, max_usd=100, run_id="other")
    assert reopened.snapshot()["charged_or_reserved_usd"] == pytest.approx(0.7)
    with pytest.raises(BudgetLedgerUnavailable, match="requires review"):
        reserve(reopened)


def test_hash_chain_and_total_can_be_independently_audited(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = ResearchBudget(path, max_usd=100, run_id="test")
    request_id = reserve(budget)
    budget.reconcile(request_id, 0.015, reason="provider_receipts")
    previous = "0" * 64
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT payload, previous_hash, event_hash FROM events ORDER BY sequence")
        for payload, stored_previous, event_hash in rows:
            assert stored_previous == previous
            encoded = json.dumps(
                {"previous_hash": previous, "event": json.loads(payload)},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("ascii")
            assert hashlib.sha256(encoded).hexdigest() == event_hash
            previous = event_hash
    assert budget.snapshot()["current_hash"] == previous


def test_failed_database_error_does_not_expose_path_details(tmp_path):
    with pytest.raises(BudgetLedgerUnavailable) as caught:
        ResearchBudget(tmp_path, max_usd=100, run_id="test")  # A directory is not a database.
    assert str(tmp_path) not in str(caught.value)


def test_environment_requires_all_fields(monkeypatch, tmp_path):
    for name in ("RSI_BUDGET_LEDGER", "RSI_MAX_API_USD", "RSI_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    assert ResearchBudget.from_env() is None
    monkeypatch.setenv("RSI_BUDGET_LEDGER", str(tmp_path / "budget.sqlite"))
    with pytest.raises(BudgetLedgerUnavailable, match="both"):
        ResearchBudget.from_env()
    monkeypatch.setenv("RSI_MAX_API_USD", "100")
    with pytest.raises(BudgetLedgerUnavailable, match="RSI_RUN_ID"):
        ResearchBudget.from_env()
    monkeypatch.setenv("RSI_RUN_ID", "preflight")
    assert ResearchBudget.from_env().run_id == "preflight"


def test_only_complete_provider_cost_receipts_authorize_refund():
    receipt = {"response": SimpleNamespace(provider_data={"usage": {"cost": 0.02}})}
    assert provider_charge([receipt], transient_retries=0) == 0.02
    assert provider_charge([receipt], transient_retries=1) is None
    assert provider_charge([{"cost": 0.02}], transient_retries=0) is None
    assert provider_charge([], transient_retries=0) is None
    assert provider_charge([receipt, {"cost": 0.01}], transient_retries=0) is None

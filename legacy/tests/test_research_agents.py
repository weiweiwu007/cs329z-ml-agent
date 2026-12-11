"""Offline role-contract tests; no provider calls or model training."""

import json

import pytest
from pydantic import ValidationError

from rsi_ml.agents import BackendError, BudgetExceeded, ProviderUnavailable
from rsi_ml.research_agents import (
    COMPONENT_FIELDS,
    DESIGN_VERSION,
    LessonDraft,
    ResearchBackend,
    ResearchProposal,
    Selection,
    validate_focus,
)
from rsi_ml.research_budget import ResearchBudget, SharedBudgetExceeded
from rsi_ml.schemas import Limits, Plan, Recipe, Usage


@pytest.fixture(autouse=True)
def isolated_budget_environment(monkeypatch):
    for name in ("RSI_BUDGET_LEDGER", "RSI_MAX_API_USD", "RSI_RUN_ID"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def recipe():
    return Recipe(
        hidden_sizes=[8],
        activation="relu",
        normalization="none",
        dropout=0,
        optimizer="adamw",
        learning_rate=0.01,
        weight_decay=0,
        batch_size=16,
        epochs=2,
        schedule="constant",
        warmup_fraction=0,
        decay_fraction=0.2,
    )


@pytest.fixture
def limits():
    return Limits(
        max_trials=4,
        max_parameters=1000,
        max_epochs=2,
        per_trial_seconds=10,
        total_compute_seconds=40,
        max_api_calls=3,
        max_context_chars=64000,
        max_output_tokens=1024,
    )


def proposal(recipe, component=None, lesson_ids=None, **changes):
    updated = Recipe.model_validate({**recipe.model_dump(), **changes})
    return ResearchProposal(
        plan=Plan(
            observation="Parent validation errors remain concentrated in class 1.",
            hypothesis="A lower learning rate may reduce oscillation.",
            predicted_effect="Validation accuracy may improve; this is untested.",
            experiment="Train the proposed recipe from prescribed initial weights.",
            recipe=updated,
        ),
        component=component,
        approach="Test conservative optimization of the current parent.",
        used_lesson_ids=lesson_ids or [],
    )


def lesson(**updates):
    return LessonDraft.model_validate(
        {
            "finding": "The paired candidate improved validation accuracy at higher cost.",
            "applicability": "This model and current training budget.",
            "caveat": "One seed; a changed bundle does not identify individual causes.",
            "next_test": "Retest a smaller optimization change.",
            "evidence_trial_ids": ["trial-0000", "trial-0001"],
            **updates,
        }
    )


def dummy(answers):
    dspy = pytest.importorskip("dspy")
    from dspy.utils import DummyLM

    return DummyLM(answers, adapter=dspy.JSONAdapter())


def test_component_partition_covers_recipe_exactly_once():
    fields = [field for group in COMPONENT_FIELDS.values() for field in group]
    assert set(fields) == set(Recipe.model_fields)
    assert len(fields) == len(set(fields))


@pytest.mark.parametrize(
    ("component", "changes"),
    [
        ("architecture", {"hidden_sizes": [16], "normalization": "layer_norm"}),
        ("optimization", {"learning_rate": 0.005, "batch_size": 32, "schedule": "cosine"}),
        ("regularization", {"dropout": 0.2, "weight_decay": 0.01}),
        ("input_or_class", {"class_weighting": "balanced", "sampling": "balanced"}),
        ("architecture", {"cnn_channels": [16, 32], "cnn_blocks": [1, 2]}),
        ("architecture", {"pooling": "mean", "freeze_embeddings": True}),
        ("input_or_class", {"max_length": 128}),
    ],
)
def test_focus_allows_one_component_without_mutating_parent(recipe, component, changes):
    original = recipe.model_dump()
    output = proposal(recipe, component=component, **changes)
    assert validate_focus(recipe, output, True) == sorted(changes)
    assert recipe.model_dump() == original


def test_focus_uses_actual_parent_not_initial_recipe(recipe):
    parent = Recipe.model_validate({**recipe.model_dump(), "dropout": 0.2})
    output = proposal(recipe, component="optimization", learning_rate=0.005)
    with pytest.raises(BackendError, match="dropout"):
        validate_focus(parent, output, True)


def test_focused_noop_and_unscoped_changes_rejected(recipe):
    with pytest.raises(BackendError, match="must change"):
        validate_focus(recipe, proposal(recipe, component="architecture"), True)
    with pytest.raises(BackendError, match="component"):
        validate_focus(recipe, proposal(recipe, learning_rate=0.005), True)
    output = proposal(recipe, component="optimization", learning_rate=0.005, dropout=0.1)
    with pytest.raises(BackendError, match="dropout"):
        validate_focus(recipe, output, True)
    assert validate_focus(recipe, proposal(recipe, learning_rate=0.005, dropout=0.1), False) == [
        "dropout",
        "learning_rate",
    ]


def test_direct_has_no_component_or_lesson_memory(recipe):
    with pytest.raises(BackendError, match="component null"):
        validate_focus(recipe, proposal(recipe, component="optimization"), False)
    with pytest.raises(BackendError, match="lessons"):
        validate_focus(recipe, proposal(recipe, lesson_ids=["lesson-1"]), False)


def test_roles_have_no_agent_generated_score_fields(recipe):
    with pytest.raises(ValidationError):
        ResearchProposal.model_validate({**proposal(recipe).model_dump(), "score": 1.0})
    with pytest.raises(ValidationError):
        LessonDraft.model_validate({**lesson().model_dump(), "score_delta": 0.1})


def test_selector_returns_only_a_listed_branch_parent_pair(limits):
    allowed = [
        {"branch_id": "branch-1", "parent_trial_id": "trial-0001"},
        {"branch_id": "branch-2", "parent_trial_id": "trial-0003"},
    ]
    valid = Selection(**allowed[1], rationale="Develop the lower-scoring but cheaper approach.")
    invalid = valid.model_copy(update={"parent_trial_id": "trial-0001"})
    lm = dummy([{"output": valid.model_dump()}, {"output": invalid.model_dump()}])
    backend = ResearchBackend(lm=lm)
    assert backend.select({"allowed_parents": allowed}, limits) == valid
    with pytest.raises(BackendError, match="branch/parent"):
        backend.select({"allowed_parents": allowed}, limits)
    assert backend.last_research_output == invalid.model_dump(mode="json")
    assert backend.usage.calls == 2
    assert len(lm.history) == 2
    assert backend.metadata["design_version"] == DESIGN_VERSION


def test_invalid_selector_context_spends_no_call(limits):
    lm = dummy([])
    backend = ResearchBackend(lm=lm)
    with pytest.raises(BackendError, match="allowed_parents"):
        backend.select({}, limits)
    with pytest.raises(BackendError, match="exactly one parent"):
        backend.select(
            {
                "allowed_parents": [
                    {"branch_id": "same", "parent_trial_id": "trial-1"},
                    {"branch_id": "same", "parent_trial_id": "trial-2"},
                ]
            },
            limits,
        )
    assert backend.usage.calls == 0
    assert not lm.history


def test_selector_prompt_requires_nested_json_instead_of_python_model_repr(limits):
    choice = Selection(
        branch_id="branch-1", parent_trial_id="trial-1", rationale="Compare evidence."
    )
    lm = dummy([{"output": choice.model_dump()}])
    backend = ResearchBackend(lm=lm)
    backend.select(
        {
            "allowed_parents": [
                {"branch_id": choice.branch_id, "parent_trial_id": choice.parent_trial_id}
            ]
        },
        limits,
    )
    prompt = "\n".join(str(message.get("content", "")) for message in lm.history[0]["messages"])
    assert "valid Python Selection" not in prompt
    assert "nested JSON object" in prompt
    assert "complete response must satisfy this JSON Schema" in prompt
    assert '"additionalProperties": false' in prompt
    assert '"parent_trial_id"' in prompt
    assert '"output": {' in prompt


def test_selector_constructor_string_is_rejected_without_conversion_or_retry(limits):
    constructor = (
        "Selection(branch_id='branch-1', parent_trial_id='trial-1', rationale='Compare evidence.')"
    )
    lm = dummy([{"output": constructor}])
    backend = ResearchBackend(lm=lm)
    with pytest.raises(BackendError, match="constructor strings are not accepted"):
        backend.select(
            {"allowed_parents": [{"branch_id": "branch-1", "parent_trial_id": "trial-1"}]}, limits
        )
    assert backend.usage.calls == 1
    assert len(lm.history) == 1
    assert constructor in backend.last_research_response_text
    assert backend.last_research_output is None


def test_proposer_uses_typed_schema_and_available_lesson_ids(recipe, limits):
    output = proposal(
        recipe, component="optimization", lesson_ids=["lesson-1"], learning_rate=0.005
    )
    lm = dummy([{"output": output.model_dump()}])
    backend = ResearchBackend(lm=lm)
    context = {
        "selected_parent": {"trial_id": "trial-0000", "recipe": recipe.model_dump()},
        "lessons": [{"lesson_id": "lesson-1", "finding": "An observed comparison."}],
        "records": [{"diagnostic_report": {"worst_class": 1}}],
    }
    result = backend.propose(context, limits, focused=True)
    assert result == output
    assert backend.usage.calls == 1
    assert "worst_class" in json.dumps(lm.history[0]["messages"])


@pytest.mark.parametrize("ids", [["unknown"], ["lesson-1", "lesson-1"]])
def test_proposer_rejects_unknown_or_duplicate_lesson_citations(recipe, limits, ids):
    output = proposal(recipe, component="optimization", lesson_ids=ids, learning_rate=0.005)
    backend = ResearchBackend(lm=dummy([{"output": output.model_dump()}]))
    with pytest.raises(BackendError, match="lesson"):
        backend.propose({"lessons": [{"lesson_id": "lesson-1"}]}, limits, focused=True)
    assert backend.usage.calls == 1


def test_direct_and_focused_receive_same_raw_report(recipe, limits):
    context = {"records": [{"trial_id": "trial-0000", "diagnostic_report": {"error": 3}}]}
    for focused in (False, True):
        output = proposal(
            recipe, component="optimization" if focused else None, learning_rate=0.005
        )
        lm = dummy([{"output": output.model_dump()}])
        ResearchBackend(lm=lm).propose(context, limits, focused=focused)
        assert '"error": 3' in json.dumps(lm.history[0]["messages"]).replace('\\"', '"')


def test_direct_rejects_accidental_memory_before_provider(limits):
    lm = dummy([])
    backend = ResearchBackend(lm=lm)
    with pytest.raises(BackendError, match="must not receive"):
        backend.propose({"lessons": [{"lesson_id": "lesson-1"}]}, limits, focused=False)
    with pytest.raises(BackendError, match="at most 20"):
        backend.propose(
            {"lessons": [{"lesson_id": str(i)} for i in range(21)]}, limits, focused=True
        )
    assert backend.usage.calls == 0
    assert not lm.history


def test_analyst_requires_both_actual_comparison_ids(limits):
    context = {"comparison": {"parent_trial_id": "trial-0000", "candidate_trial_id": "trial-0001"}}
    valid = lesson()
    invalid = lesson(evidence_trial_ids=["trial-0000", "trial-9999"])
    backend = ResearchBackend(
        lm=dummy(
            [
                {"output": valid.model_dump()},
                {"output": invalid.model_dump()},
            ]
        )
    )
    assert backend.learn(context, limits) == valid
    with pytest.raises(BackendError, match="compared parent and candidate"):
        backend.learn(context, limits)
    assert backend.usage.calls == 2


def test_invalid_json_response_is_not_repaired(recipe, limits):
    lm = dummy([{"output": {"plan": "invalid"}}])
    backend = ResearchBackend(lm=lm)
    with pytest.raises(BackendError, match="invalid research-role response"):
        backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 1
    assert len(lm.history) == 1
    assert backend.last_research_output is None
    assert backend.last_research_response_text is not None
    assert "invalid" in backend.last_research_response_text


def test_malformed_response_text_is_retained_and_reset(limits, monkeypatch):
    from types import SimpleNamespace

    backend = ResearchBackend(lm=dummy([]))
    raw_text = "The model emitted malformed JSON: {unfinished"
    monkeypatch.setattr(
        backend,
        "_send",
        lambda *_: SimpleNamespace(text=raw_text, finish_reason="stop"),
    )
    with pytest.raises(BackendError, match="invalid research-role response"):
        backend.propose({}, limits, focused=False)
    assert backend.last_research_response_text == raw_text
    assert backend.last_research_output is None
    assert backend.usage.calls == 1
    # Invalid next-call context must not accidentally inherit the previous response.
    with pytest.raises(BackendError, match="allowed_parents"):
        backend.select({}, limits)
    assert backend.last_research_response_text is None


def test_restore_usage_and_all_role_calls_share_budget(recipe, limits):
    lm = dummy([{"output": proposal(recipe, learning_rate=0.005).model_dump()}])
    backend = ResearchBackend(lm=lm)
    backend.restore_usage(Usage(calls=2, input_tokens=11, output_tokens=7, cost_usd=None))
    backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 3
    assert backend.usage.input_tokens >= 11
    assert backend.usage.cost_usd is None
    with pytest.raises(BudgetExceeded, match="budget"):
        backend.learn(
            {
                "comparison": {
                    "parent_trial_id": "trial-0000",
                    "candidate_trial_id": "trial-0001",
                }
            },
            limits,
        )
    assert len(lm.history) == 1


def test_oversized_context_spends_no_call(recipe, limits):
    backend = ResearchBackend(lm=dummy([]))
    with pytest.raises(BudgetExceeded, match="max_context_chars"):
        backend.propose({"raw_report": "x" * limits.max_context_chars}, limits, focused=False)
    assert backend.usage.calls == 0


def test_provider_failure_keeps_resume_accounting_and_sanitizes_message(recipe, limits):
    dspy = pytest.importorskip("dspy")

    class UnavailableLM(dspy.BaseLM):
        def __init__(self):
            super().__init__("offline/test")

        def __call__(self, *args, **kwargs):
            raise dspy.clients.errors.LMAuthError("Authorization: Bearer secret")

    backend = ResearchBackend(lm=UnavailableLM())
    with pytest.raises(ProviderUnavailable) as caught:
        backend.propose({}, limits, focused=False)
    assert "secret" not in str(caught.value)
    assert backend.usage.calls == 1
    assert backend.usage.cost_usd is None
    assert not backend.usage.tokens_known


def test_shared_budget_rejection_happens_before_provider_call(recipe, limits, tmp_path):
    budget = ResearchBudget(tmp_path / "budget.sqlite", max_usd=0.001, run_id="test")
    lm = dummy([])
    backend = ResearchBackend(model="openrouter/openai/gpt-6-luna", lm=lm, budget=budget)
    with pytest.raises(SharedBudgetExceeded, match="Shared project API dollar ceiling"):
        backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 0
    assert not lm.history
    assert budget.snapshot()["request_counts"] == {}


def test_missing_provider_cost_keeps_conservative_reservation(recipe, limits, tmp_path):
    budget = ResearchBudget(tmp_path / "budget.sqlite", max_usd=100, run_id="test")
    lm = dummy([{"output": proposal(recipe, learning_rate=0.005).model_dump()}])
    backend = ResearchBackend(model="openrouter/openai/gpt-6-luna", lm=lm, budget=budget)
    backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 1
    assert budget.snapshot()["request_counts"] == {"uncertain": 1}
    assert budget.snapshot()["charged_or_reserved_usd"] > 0


def test_failed_provider_request_retains_budget_reservation(limits, tmp_path, monkeypatch):
    budget = ResearchBudget(tmp_path / "budget.sqlite", max_usd=100, run_id="test")
    backend = ResearchBackend(model="openrouter/openai/gpt-6-luna", lm=dummy([]), budget=budget)

    def unavailable(*args):
        raise ProviderUnavailable("Provider unavailable; resume when it recovers.")

    monkeypatch.setattr(backend, "_send", unavailable)
    with pytest.raises(ProviderUnavailable):
        backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 1
    assert budget.snapshot()["request_counts"] == {"uncertain": 1}
    assert budget.snapshot()["charged_or_reserved_usd"] > 0


def test_retry_with_only_final_receipt_does_not_claim_complete_usage(recipe, limits, monkeypatch):
    lm = dummy([{"output": proposal(recipe, learning_rate=0.005).model_dump()}])
    backend = ResearchBackend(lm=lm)

    def retried(lm, request, dspy):
        backend.usage.transient_retries += 1
        return lm(request)

    def final_receipt(entries):
        assert entries
        backend.usage.tokens_known = True
        backend.usage.cost_usd = 0.01
        backend._known_cost = True

    monkeypatch.setattr(backend, "_send", retried)
    monkeypatch.setattr(backend, "_record_usage", final_receipt)
    backend.propose({}, limits, focused=False)
    assert backend.usage.calls == 1
    assert backend.usage.transient_retries == 1
    assert not backend.usage.tokens_known
    assert backend.usage.cost_usd is None

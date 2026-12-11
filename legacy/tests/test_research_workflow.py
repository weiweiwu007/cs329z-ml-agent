"""V2 orchestration with synthetic receipts only; run on the VM, never local training."""

from copy import deepcopy
from pathlib import Path

import pytest

from rsi_ml.agents import BackendError, BudgetExceeded
from rsi_ml.cli import load_policy, load_task
from rsi_ml.research_agents import LessonDraft, ResearchProposal, Selection
from rsi_ml.research_budget import SharedBudgetExceeded
from rsi_ml.research_workflow import DESIGN_VERSION, ResearchWorkflow
from rsi_ml.schemas import Plan, Recipe, TrialResult, Usage
from rsi_ml.storage import read_json, write_json

ROOT = Path(__file__).parents[1]


class FixtureBackend:
    name = "dspy"

    def __init__(self, *, invalid_scope=False, bad_evidence=False):
        self.metadata = {"backend": "fixture-only", "design_version": DESIGN_VERSION}
        self.usage = Usage(cost_usd=0)
        self.contexts = []
        self.invalid_scope = invalid_scope
        self.bad_evidence = bad_evidence

    def restore_usage(self, usage):
        self.usage = usage.model_copy(deep=True)

    def _count(self, role, context, limits):
        if self.usage.calls >= limits.max_api_calls:
            raise BudgetExceeded("API call budget exhausted.")
        self.usage.calls += 1
        self.usage.cost_usd += 0.01
        self.contexts.append((role, deepcopy(context)))

    def select(self, context, limits):
        self._count("selector", context, limits)
        # Deliberately develop the weaker lineage: this must remain possible.
        selected = next(row for row in context["allowed_parents"] if row["branch_id"] == "branch-2")
        return Selection(
            **selected, rationale="Investigate the second approach despite its lower score."
        )

    def propose(self, context, limits, *, focused):
        self._count("proposer", context, limits)
        parent = context["selected_parent"]
        recipe = Recipe.model_validate(parent["recipe"])
        recipe.learning_rate += 0.0001 * context["history_count"]
        if self.invalid_scope:
            recipe.dropout = 0.7
        return ResearchProposal(
            plan=Plan(
                observation="The parent has a measured validation score.",
                hypothesis="A different optimizer step size may improve this recipe.",
                predicted_effect="Validation accuracy may improve.",
                experiment="Change the learning rate only.",
                recipe=recipe,
                evidence_ids=[parent["trial_id"]],
            ),
            component="optimization" if focused else None,
            used_lesson_ids=[context["lessons"][-1]["lesson_id"]] if context["lessons"] else [],
            approach=f"Investigate approach {context['history_count']}",
        )

    def learn(self, context, limits):
        self._count("analyst", context, limits)
        comparison = context["comparison"]
        return LessonDraft(
            finding="The recorded comparison shows the observed direction of the change.",
            applicability="This task, starting model, and training seed only.",
            caveat="One comparison cannot establish a general causal effect.",
            next_test="Try another allowed value while keeping the other components fixed.",
            evidence_trial_ids=[
                comparison["parent_trial_id"],
                "invented" if self.bad_evidence else comparison["candidate_trial_id"],
            ],
        )


@pytest.fixture
def setup(monkeypatch):
    task = load_task(ROOT / "configs/mlp-demo.json")
    task.stop_on_target = False
    task.limits.max_trials = 4
    task.limits.max_api_calls = 40
    task.limits.max_context_chars = 200000
    task.limits.total_compute_seconds = 100
    task.dataset.test_csv = "/private/held-out-labels.csv"
    policy = load_policy(ROOT / "configs/policy.json")
    monkeypatch.setattr("rsi_ml.research_workflow.preflight", lambda *_: [])
    monkeypatch.setattr("rsi_ml.research_workflow.require_device", lambda *_: None)
    monkeypatch.setattr("rsi_ml.research_workflow.validate_recipe", lambda *_: 100)
    monkeypatch.setattr("rsi_ml.research_workflow.environment", lambda: {"fixture": True})
    monkeypatch.setattr(
        "rsi_ml.research_workflow.comparable_environment", lambda: {"fixture": True}
    )
    monkeypatch.setattr(
        "rsi_ml.research_workflow.prepare_task",
        lambda *_: {"starting_model_hash": "same-initial-weights", "dataset_hash": "same-data"},
    )
    monkeypatch.setattr(
        "rsi_ml.research_workflow.diagnostic_report",
        lambda path: {"sentinel": "identical-detailed-access", "trial": path.name},
    )
    monkeypatch.setattr("rsi_ml.research_workflow.write_report", lambda *_: None)
    return task, policy


def tools(monkeypatch, scores=(0.5, 0.7, 0.6, 0.8)):
    sequence = iter(scores)
    launched = []
    adopted = []

    def receipt(task, recipe, out):
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "recipe.json", recipe)
        score = next(sequence)
        result = TrialResult(
            status="completed" if score is not None else "failed",
            compute_seconds=1,
            metrics={"accuracy": score, "macro_f1": score} if score is not None else {},
            error=None if score is not None else "Synthetic failed experiment.",
        )
        write_json(out / "result.json", result)
        return result

    def baseline(task, source, out, prepared):
        adopted.append(source)
        return receipt(task, task.initial_recipe, out)

    def execute(task, recipe, prepared, out, timeout):
        launched.append(recipe.model_dump(mode="json"))
        return receipt(task, recipe, out)

    monkeypatch.setattr("rsi_ml.research_workflow.adopt_baseline", baseline)
    monkeypatch.setattr("rsi_ml.research_workflow.run_trial", execute)
    return adopted, launched


def workflow(tmp_path, setup, variant, backend=None):
    task, policy = setup
    return ResearchWorkflow(
        task,
        policy,
        backend or FixtureBackend(),
        tmp_path / variant,
        variant=variant,
        baseline_dir=tmp_path / "verified-baseline",
    )


@pytest.mark.parametrize("variant", ["A", "C"])
def test_single_search_uses_best_completed_parent(tmp_path, monkeypatch, setup, variant):
    tools(monkeypatch)
    agent = workflow(tmp_path, setup, variant)
    summary = agent.run()
    state = read_json(agent.root / "state.json")
    assert summary.total_trials == 4
    assert state["trial_metadata"]["trial-0003"]["parent_trial_id"] == "trial-0001"
    assert state["branches"]["main"]["best_trial_id"] == "trial-0003"
    assert not any(role == "selector" for role, _ in agent.backend.contexts)


@pytest.mark.parametrize("variant", ["B", "D"])
def test_two_approaches_and_active_choice_of_weaker_branch(tmp_path, monkeypatch, setup, variant):
    tools(monkeypatch)
    agent = workflow(tmp_path, setup, variant)
    agent.run()
    state = read_json(agent.root / "state.json")
    metadata = state["trial_metadata"]
    assert metadata["trial-0001"]["parent_trial_id"] == "trial-0000"
    assert metadata["trial-0002"]["parent_trial_id"] == "trial-0000"
    assert metadata["trial-0001"]["approach"] != metadata["trial-0002"]["approach"]
    assert metadata["trial-0003"]["branch_id"] == "branch-2"
    assert metadata["trial-0003"]["parent_trial_id"] == "trial-0002"
    assert state["branches"]["branch-1"]["best_trial_id"] == "trial-0001"
    assert state["branches"]["branch-2"]["best_trial_id"] == "trial-0003"


@pytest.mark.parametrize("variant", ["A", "B", "C", "D"])
def test_equal_report_access_without_test_data(tmp_path, monkeypatch, setup, variant):
    tools(monkeypatch)
    agent = workflow(tmp_path, setup, variant)
    agent.run()
    contexts = [context for role, context in agent.backend.contexts if role == "proposer"]
    assert contexts[0]["records"][0]["diagnostic_report"]["sentinel"] == "identical-detailed-access"
    assert all("test_csv" not in context["task"]["dataset"] for context in contexts)
    assert all("/private/held-out-labels.csv" not in str(context) for context in contexts)
    assert contexts[0]["lessons"] == []
    if variant in {"A", "B"}:
        assert all(context["lessons"] == [] for context in contexts)
    assert read_json(agent.root / "manifest.json")["design_version"] == DESIGN_VERSION


def test_focused_scope_repairs_are_counted_without_training(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    _, launched = tools(monkeypatch, (0.5,))
    agent = workflow(tmp_path, setup, "C", FixtureBackend(invalid_scope=True))
    summary = agent.run()
    assert launched == []
    assert summary.total_trials == 2
    assert summary.usage.calls == 3
    assert summary.usage.cost_usd == pytest.approx(0.03)
    state = read_json(agent.root / "state.json")
    assert state["experiments"][1]["result"]["status"] == "rejected"
    assert len(list((agent.root / "research/operations").glob("*/call.json"))) == 3


def test_lessons_use_code_computed_comparison_and_cross_branch_citations(
    tmp_path, monkeypatch, setup
):
    tools(monkeypatch)
    agent = workflow(tmp_path, setup, "D")
    agent.run()
    state = read_json(agent.root / "state.json")
    lesson = state["lessons"][0]
    assert lesson["comparison"]["score_delta"] == pytest.approx(0.2)
    assert lesson["comparison"]["recipe_diff"].keys() == {"learning_rate"}
    assert set(lesson["evidence_trial_ids"]) == {"trial-0000", "trial-0001"}
    # A lesson from branch 1 is visible and cited during branch 2's first proposal.
    assert state["trial_metadata"]["trial-0002"]["used_lesson_ids"] == ["lesson-0001"]
    assert state["lessons"][0]["branch_id"] == "branch-1"
    assert state["trial_metadata"]["trial-0002"]["branch_id"] == "branch-2"
    assert len(state["lessons"]) == 3
    analyst_context = next(context for role, context in agent.backend.contexts if role == "analyst")
    assert "parent" not in analyst_context["comparison"]
    assert "candidate" not in analyst_context["comparison"]
    assert "selected_parent" not in analyst_context
    assert len([row for row in analyst_context["records"] if row["trial_id"] == "trial-0000"]) == 1
    assert len([row for row in analyst_context["records"] if row["trial_id"] == "trial-0001"]) == 1
    assert "parent" in lesson["comparison"] and "candidate" in lesson["comparison"]


def test_invalid_lesson_evidence_never_enters_memory(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    tools(monkeypatch, (0.5, 0.7))
    agent = workflow(tmp_path, setup, "C", FixtureBackend(bad_evidence=True))
    summary = agent.run()
    assert read_json(agent.root / "state.json")["lessons"] == []
    assert summary.total_trials == 2
    assert summary.usage.calls == 4  # proposal + three bounded analyst attempts
    assert summary.best_score == 0.7


def test_completed_resume_and_version_guard(tmp_path, monkeypatch, setup):
    adopted, launched = tools(monkeypatch)
    original = workflow(tmp_path, setup, "A")
    first = original.run()
    second = workflow(tmp_path, setup, "A").run(resume=True)
    assert first == second
    assert len(adopted) == 1 and len(launched) == 3
    manifest = read_json(original.root / "manifest.json")
    manifest["design_version"] = "v1"
    write_json(original.root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="unchanged design"):
        workflow(tmp_path, setup, "A").run(resume=True)


def test_completed_training_receipt_recovered_without_reexecution(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    _, launched = tools(monkeypatch, (0.5, 0.7))
    original = workflow(tmp_path, setup, "A")
    record = original._record

    def crash(state, result, recipe=None):
        if state["experiments"]:
            raise OSError("Synthetic crash after result.json, before graph commit.")
        record(state, result, recipe)

    original._record = crash
    with pytest.raises(OSError, match="Synthetic crash"):
        original.run()
    assert len(launched) == 1
    recovered = workflow(tmp_path, setup, "A").run(resume=True, recover=True)
    assert recovered.best_score == 0.7
    assert recovered.total_trials == 2
    assert len(launched) == 1


def test_paid_response_recovered_without_second_call(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    tools(monkeypatch, (0.5, 0.7))
    original = workflow(tmp_path, setup, "A")

    def crash(*_):
        raise OSError("Synthetic crash after paid response.")

    monkeypatch.setattr("rsi_ml.research_workflow.validate_recipe", crash)
    with pytest.raises(OSError, match="paid response"):
        original.run()
    assert original.backend.usage.calls == 1
    monkeypatch.setattr("rsi_ml.research_workflow.validate_recipe", lambda *_: 100)
    resumed = workflow(tmp_path, setup, "A")
    summary = resumed.run(resume=True, recover=True)
    assert summary.usage.calls == 1
    assert resumed.backend.contexts == []


def test_unknown_paid_call_cost_blocks_recovery(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    tools(monkeypatch, (0.5, 0.7))
    original = workflow(tmp_path, setup, "A")

    def crash(*_):
        raise OSError("Synthetic interruption.")

    monkeypatch.setattr("rsi_ml.research_workflow.validate_recipe", crash)
    with pytest.raises(OSError):
        original.run()
    pending = read_json(original.root / "inflight.json")
    receipt_path = original.root / "research/operations" / pending["operation"] / "call.json"
    receipt = read_json(receipt_path)
    receipt["status"] = "started"
    receipt.pop("usage_after")
    receipt.pop("output")
    write_json(receipt_path, receipt)
    resumed = workflow(tmp_path, setup, "A")
    with pytest.raises(RuntimeError, match="no replayable output"):
        resumed.run(resume=True, recover=True)
    assert resumed.backend.contexts == []


def test_failed_training_stays_counted_and_does_not_replace_branch_best(
    tmp_path, monkeypatch, setup
):
    tools(monkeypatch, (0.5, 0.7, None, 0.6))
    agent = workflow(tmp_path, setup, "B")
    summary = agent.run()
    state = read_json(agent.root / "state.json")
    assert summary.total_trials == 4
    assert summary.total_compute_seconds >= 4
    assert state["trial_metadata"]["trial-0003"]["parent_trial_id"] == "trial-0000"
    assert state["branches"]["branch-1"]["best_trial_id"] == "trial-0001"


@pytest.mark.parametrize("variant", ["B", "D"])
def test_subbaseline_founders_remain_real_branch_parents(tmp_path, monkeypatch, setup, variant):
    tools(monkeypatch, (0.8, 0.6, 0.55, 0.65))
    agent = workflow(tmp_path, setup, variant)
    summary = agent.run()
    state = read_json(agent.root / "state.json")
    assert state["branches"]["branch-1"]["best_trial_id"] == "trial-0001"
    assert state["trial_metadata"]["trial-0003"]["parent_trial_id"] == "trial-0002"
    assert state["branches"]["branch-2"]["best_trial_id"] == "trial-0003"
    assert summary.best_score == 0.8  # Global incumbent still includes the shared baseline.


def test_invalid_selector_is_repaired_before_any_proposal(tmp_path, monkeypatch, setup):
    tools(monkeypatch, (0.5, 0.7, 0.6))

    class InvalidSelector(FixtureBackend):
        def select(self, context, limits):
            self._count("selector", context, limits)
            return Selection(
                branch_id="invented", parent_trial_id="trial-0001", rationale="Invalid."
            )

    agent = workflow(tmp_path, setup, "B", InvalidSelector())
    summary = agent.run()
    state = read_json(agent.root / "state.json")
    assert state["experiments"][-1]["result"]["status"] == "rejected"
    assert summary.usage.calls == 5  # two founding proposals + three selector attempts
    assert summary.total_trials == 4


def test_variant_override_cannot_disable_reports(tmp_path, setup):
    with pytest.raises(ValueError, match="contradict"):
        ResearchWorkflow(
            *setup,
            FixtureBackend(),
            tmp_path / "bad",
            variant="A",
            baseline_dir=tmp_path / "baseline",
            variant_settings={"automatic_diagnostics": False},
        )


def test_shared_dollar_guard_pauses_without_claiming_run_complete(tmp_path, monkeypatch, setup):
    tools(monkeypatch, (0.5,))

    class DollarGuard(FixtureBackend):
        def propose(self, context, limits, *, focused):
            raise SharedBudgetExceeded("Shared project dollar guard reached.")

    agent = workflow(tmp_path, setup, "A", DollarGuard())
    with pytest.raises(SharedBudgetExceeded, match="dollar guard"):
        agent.run()
    state = read_json(agent.root / "state.json")
    assert state["next_node"] == "proposal"
    assert len(state["experiments"]) == 1
    assert not (agent.root / "summary.json").exists()
    assert not (agent.root / "inflight.json").exists()
    assert state["usage"]["calls"] == 0


def test_malformed_paid_response_text_retained_for_failure_analysis(tmp_path, monkeypatch, setup):
    setup[0].limits.max_trials = 2
    tools(monkeypatch, (0.5,))

    class MalformedResponse(FixtureBackend):
        def propose(self, context, limits, *, focused):
            self._count("proposer", context, limits)
            self.last_research_response_text = '{"plan": unfinished model text'
            raise BackendError("Invalid JSON in typed response.")

    agent = workflow(tmp_path, setup, "A", MalformedResponse())
    summary = agent.run()
    receipts = [
        read_json(path) for path in (agent.root / "research/operations").glob("*/call.json")
    ]
    assert len(receipts) == 3
    assert all(receipt["status"] == "failed" for receipt in receipts)
    assert all(receipt["response_text"] == '{"plan": unfinished model text' for receipt in receipts)
    assert summary.usage.calls == 3
    assert summary.usage.cost_usd == pytest.approx(0.03)

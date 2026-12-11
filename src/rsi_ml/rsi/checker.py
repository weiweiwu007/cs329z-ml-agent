"""Checker: format, fields, limits, dry run. Nothing reaches the trainer unchecked."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from pydantic import ValidationError

from rsi_ml.schemas import Recipe, TaskSpec, digest
from rsi_ml.tasks.registry import validate_recipe

from .protocol import ProtocolError, parse_object
from .statement import editable_fields, recipe_from

MAX_ANALYSIS_CHARS = 1500


class CheckFailure(Exception):
    """A reply the loop refuses. The message is sent back to the LLM verbatim."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"{stage}: {message}")
        self.stage, self.message = stage, message


@dataclass
class Proposal:
    reason: str
    settings: dict
    recipe: Recipe
    parameter_count: int
    dry_run: dict


def _schema_message(error: ValidationError) -> str:
    parts = []
    for item in error.errors()[:8]:
        where = ".".join(str(part) for part in item["loc"]) or "settings"
        parts.append(f"{where}: {item['msg']}")
    return "; ".join(parts)


def check_proposal(
    text: str,
    task: TaskSpec,
    seen: dict[str, str],
    dry_run: Callable[[Recipe], dict],
) -> Proposal:
    """`seen` maps the hash of every recipe already trained to the run that trained it."""
    # 1. Format.
    try:
        obj = parse_object(text, {"reason", "settings"})
    except ProtocolError as error:
        raise CheckFailure("format", str(error)) from None
    reason, settings = obj["reason"], obj["settings"]
    if not isinstance(reason, str) or not reason.strip():
        raise CheckFailure("format", "reason must be a non-empty string.")
    if not isinstance(settings, dict):
        raise CheckFailure("format", "settings must be a JSON object.")
    # 2. Fields.
    wanted = set(editable_fields(task))
    if set(settings) != wanted:
        raise CheckFailure(
            "fields",
            f"settings must hold exactly the fields in task.settings_fields. "
            f"Missing: {sorted(wanted - set(settings))}. "
            f"Not allowed: {sorted(set(settings) - wanted)}.",
        )
    try:
        recipe = recipe_from(task, settings)
    except ValidationError as error:
        raise CheckFailure("fields", _schema_message(error)) from None
    # 3. Limits.
    try:
        count = validate_recipe(task, recipe)
    except ValueError as error:
        raise CheckFailure("limits", str(error)) from None
    key = digest(recipe)
    if key in seen:
        raise CheckFailure(
            "limits", f"These exact settings were already trained ({seen[key]}). Change something."
        )
    # 4. Dry run: build the model and push one batch through it.
    report = dry_run(recipe)
    if not report.get("ok"):
        raise CheckFailure("dry run", str(report.get("error", "The model could not be built.")))
    return Proposal(reason.strip(), settings, recipe, count, report)


def check_analysis(text: str) -> str:
    try:
        obj = parse_object(text, {"analysis"})
    except ProtocolError as error:
        raise CheckFailure("format", str(error)) from None
    analysis = obj["analysis"]
    if not isinstance(analysis, str) or not analysis.strip():
        raise CheckFailure("format", "analysis must be a non-empty string.")
    if len(analysis) > MAX_ANALYSIS_CHARS:
        raise CheckFailure(
            "format", f"analysis is {len(analysis)} characters; keep it under 120 words."
        )
    return analysis.strip()


def check_update(
    text: str, bullets: list[dict], next_id: int, known_runs: set[str]
) -> tuple[str, list[dict], list[dict], int]:
    """Validate a playbook update and apply it. Bullet numbers refer to the playbook as shown.

    Returns the reason, the accepted edits, the bullets after the edits, and the next bullet id.
    """
    import re

    from .prompts import GENERAL_BULLETS, MAX_BULLET_WORDS, MAX_BULLETS, MAX_EDITS

    try:
        obj = parse_object(text, {"reason", "edits"})
    except ProtocolError as error:
        raise CheckFailure("format", str(error)) from None
    reason, edits = obj["reason"], obj["edits"]
    if not isinstance(reason, str) or not reason.strip():
        raise CheckFailure("format", "reason must be a non-empty string.")
    if not isinstance(edits, list) or not all(isinstance(edit, dict) for edit in edits):
        raise CheckFailure("format", "edits must be a list of JSON objects (it can be empty).")
    if len(edits) > MAX_EDITS:
        raise CheckFailure("limits", f"At most {MAX_EDITS} edits; this reply has {len(edits)}.")
    after = [dict(bullet) for bullet in bullets]
    removed, touched, added, accepted = set(), set(), [], []
    for position, edit in enumerate(edits, 1):
        where = f"edit {position}"
        action = edit.get("action")
        if action not in ("add", "rewrite", "delete"):
            raise CheckFailure("format", f"{where}: action must be add, rewrite or delete.")
        allowed = {"action", "runs"} | ({"text"} if action != "delete" else set())
        allowed |= {"bullet"} if action != "add" else set()
        present = {key for key, value in edit.items() if value is not None}
        if present != allowed:
            raise CheckFailure(
                "format", f"{where}: a {action} edit must have exactly the keys {sorted(allowed)}."
            )
        runs = edit["runs"]
        if not isinstance(runs, list) or not runs or not all(isinstance(r, str) for r in runs):
            raise CheckFailure("format", f"{where}: runs must be a non-empty list of run numbers.")
        unknown = sorted(set(runs) - known_runs)
        if unknown:
            raise CheckFailure(
                "fields", f"{where}: these runs are not in the log: {unknown}. "
                f"Known runs: {sorted(known_runs)}."
            )
        record = {"action": action, "runs": runs}
        if action != "delete":
            words = edit["text"]
            if not isinstance(words, str) or not words.strip():
                raise CheckFailure("format", f"{where}: text must be a non-empty string.")
            words = " ".join(words.split())
            if len(words.split()) > MAX_BULLET_WORDS:
                raise CheckFailure(
                    "limits", f"{where}: the bullet has {len(words.split())} words; "
                    f"the limit is {MAX_BULLET_WORDS}."
                )
            listed = re.search(r"\[\s*\d+(?:\s*,\s*\d+)+\s*\]", words) if GENERAL_BULLETS else None
            if listed:
                raise CheckFailure(
                    "limits", f"{where}: the bullet names a complete architecture "
                    f"({listed.group(0)}). State the lesson through properties of the task and "
                    "give a direction or a rough value instead."
                )
            record["text"] = words
        if action != "add":
            number = edit["bullet"]
            if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= len(bullets):
                raise CheckFailure(
                    "fields", f"{where}: bullet must be a number from 1 to {len(bullets)} "
                    "(the current playbook)." if bullets else
                    f"{where}: the playbook is empty, so there is no bullet to {action}."
                )
            if number in touched:
                raise CheckFailure("fields", f"{where}: bullet {number} is edited twice.")
            touched.add(number)
            record["bullet"] = number
            record["id"] = bullets[number - 1]["id"]
            record["old_text"] = bullets[number - 1]["text"]
            if action == "delete":
                removed.add(number)
            else:
                after[number - 1]["text"] = record["text"]
        else:
            record["id"] = f"b{next_id}"
            next_id += 1
            added.append({"id": record["id"], "text": record["text"]})
        accepted.append(record)
    after = [bullet for number, bullet in enumerate(after, 1) if number not in removed] + added
    if len(after) > MAX_BULLETS:
        raise CheckFailure(
            "limits", f"The playbook would hold {len(after)} bullets; the limit is {MAX_BULLETS}. "
            "Delete or rewrite a bullet instead of adding one."
        )
    return reason.strip(), accepted, after, next_id

"""Data-only checks for deferred SST-2 test labels; no training or model calls."""

import json
from types import SimpleNamespace

import pytest

from rsi_ml.prepare import build_sst2, prepare_all
from rsi_ml.storage import write_json
from rsi_ml.tasks.registry import load_split


def _rows(monkeypatch, *, bad_split=None):
    rows = {
        "train": [{"sentence": "train a", "label": 0}, {"sentence": "train b", "label": 1}],
        "validation": [
            {"sentence": "validation a", "label": 1},
            {"sentence": "validation b", "label": 0},
        ],
        "test": [{"sentence": "test a", "label": -1}, {"sentence": "test b", "label": -1}],
    }
    if bad_split:
        rows[bad_split][0]["label"] = -1
    monkeypatch.setattr(
        "rsi_ml.prepare._parquet_rows", lambda path: rows[path.stem.removeprefix("glue-sst2-")]
    )
    return rows


def test_withheld_sst2_preserves_rows_and_cannot_be_graded(tmp_path, monkeypatch):
    original = _rows(monkeypatch)
    # No SetFit file exists: baseline-only preparation must not depend on that join.
    manifest = build_sst2(tmp_path, labeled_test=False)
    assert manifest["test_labels"] == "withheld"
    assert manifest["test_evaluation_allowed"] is False
    assert "withheld" in manifest["revision"]
    assert "no test evaluation" in manifest["selection_rule"]
    for split, expected in original.items():
        records = [
            json.loads(line)
            for line in (tmp_path / "selected/sst2" / f"{split}.jsonl").read_text().splitlines()
        ]
        assert [{k: row[k] for k in ("sentence", "label")} for row in records] == expected
    entry = manifest["splits"]["test"]
    task = SimpleNamespace(
        adapter="text_classification",
        dataset=SimpleNamespace(
            test_sha256=entry["sha256"],
            test_rows=entry["rows"],
            text_columns=["sentence"],
            label_column="label",
            num_classes=2,
        ),
    )
    with pytest.raises(ValueError, match="integer labels"):
        load_split(task, "test", source=tmp_path / "selected/sst2/test.jsonl")


@pytest.mark.parametrize("bad_split", ["train", "validation"])
def test_withheld_mode_still_rejects_unlabeled_training_data(tmp_path, monkeypatch, bad_split):
    _rows(monkeypatch, bad_split=bad_split)
    with pytest.raises(ValueError, match="public binary labels"):
        build_sst2(tmp_path, labeled_test=False)


def test_default_sst2_still_requires_complete_label_mapping(tmp_path, monkeypatch):
    _rows(monkeypatch)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / "setfit-sst2-test.jsonl").write_text(
        json.dumps({"text": "unmatched", "label": 0}) + "\n"
    )
    with pytest.raises(ValueError, match="2 GLUE SST-2 test sentences have no labeled match"):
        build_sst2(tmp_path)


@pytest.mark.parametrize("baseline_only", [False, True])
def test_cached_sst2_cannot_silently_change_label_mode(tmp_path, baseline_only):
    write_json(
        tmp_path / "selected/sst2/manifest.json",
        {"test_labels": "labeled" if baseline_only else "withheld"},
    )
    with pytest.raises(ValueError, match="test-label mode differs"):
        prepare_all(tmp_path, fetch=False, tasks={"sst2"}, baseline_only=baseline_only)

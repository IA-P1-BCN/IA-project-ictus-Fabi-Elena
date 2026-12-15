"""Evalúa el protocolo con datos sintéticos, sin consumir el holdout real."""

import json

import numpy as np
import pandas as pd
import pytest

from src import final_evaluation as final
from src.train import make_splits, sha256
from test_train import make_frame


@pytest.fixture
def evaluation_fixture(tmp_path, monkeypatch):
    frame = make_frame(100)
    data = tmp_path / "data.csv"
    frame.to_csv(data, index=False)
    train, val, test = make_splits(frame)
    metrics = {"n": len(val), "positivos": int(val.stroke.sum()), "recall": 0.8,
               "precision": 0.2, "f1": 0.32, "roc_auc": 0.8, "accuracy": 0.8, "umbral": 0.52}
    summary = {"dataset_sha256": sha256(data), "test_evaluated": False, "batch_id": "synthetic",
               "selected": "logistic_balanced", "best_keras": "keras_fixed", "selection_rule": "validation only",
               "split": {"train": len(train), "validation": len(val), "test_reserved": len(test)},
               "results": {"logistic_balanced": metrics, "keras_fixed": {**metrics, "precision": 0.19, "umbral": 0.57}}}
    bundles = tmp_path / "bundles"
    for name, m in summary["results"].items():
        folder = bundles / name / "bundle"
        folder.mkdir(parents=True)
        kind = "keras" if name.startswith("keras") else "sklearn"
        model_name = "model.keras" if kind == "keras" else "model.joblib"
        (folder / model_name).write_bytes(b"synthetic-model")
        (folder / "preprocessor.joblib").write_bytes(b"synthetic-preprocessor")
        config = {"name": name, "kind": kind, "dataset_sha256": summary["dataset_sha256"], "threshold": m["umbral"],
                  "model_sha256": sha256(folder / model_name), "preprocessor_sha256": sha256(folder / "preprocessor.joblib"),
                  "metadata": {"parameters": {"seed": 42}, "versions": {"fixture": "synthetic"}}}
        (folder / "config.json").write_text(json.dumps(config))
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps(summary))
    calls = []

    class SyntheticPredictor:
        def __init__(self, path):
            self.name = path.parent.name

        def predict_frame(self, part):
            assert (tmp_path / "final.json.lock").exists(), "El plan debe bloquearse antes de la inferencia"
            calls.append((self.name, len(part)))
            return pd.DataFrame({"probability": np.where(part.age > 50, 0.7, 0.2)}, index=part.index)

    monkeypatch.setattr(final, "BundlePredictor", SyntheticPredictor)
    return dict(data=data, experiments_path=path, bundles=bundles, output=tmp_path / "final.json", report=tmp_path / "report.md"), calls, summary


def test_evaluates_frozen_models_once_and_reuses_without_inference(evaluation_fixture, monkeypatch):
    args, calls, summary = evaluation_fixture
    result, reused = final.evaluate_once(**args)
    assert reused is False
    assert result["plan"]["selected_before_test"] == "logistic_balanced"
    assert result["selection_changed_after_test"] is False
    assert calls == [("logistic_balanced", 60), ("logistic_balanced", 20), ("keras_fixed", 60), ("keras_fixed", 20)]
    for name, metrics in result["models"].items():
        assert metrics["test"]["umbral"] == summary["results"][name]["umbral"]
        assert metrics["gap_points"]["recall"] == pytest.approx(100 * (metrics["train"]["recall"] - metrics["test"]["recall"]))
    monkeypatch.setattr(final, "load_experiments", lambda *_: pytest.fail("No releer modelos para reevaluar test"))
    again, reused = final.evaluate_once(**args)
    assert reused is True and again == result and len(calls) == 4
    assert "train–test" in args["report"].read_text()


def test_changed_threshold_is_rejected_before_inference(evaluation_fixture):
    args, calls, _ = evaluation_fixture
    path = args["bundles"] / "keras_fixed/bundle/config.json"
    config = json.loads(path.read_text())
    config["threshold"] = 0.1
    path.write_text(json.dumps(config))
    with pytest.raises(final.FinalEvaluationError, match="umbral"):
        final.evaluate_once(**args)
    assert not calls and not args["output"].exists()


def test_different_dataset_is_rejected(evaluation_fixture):
    args, calls, _ = evaluation_fixture
    args["data"].write_text(args["data"].read_text() + "\n")
    with pytest.raises(final.FinalEvaluationError, match="dataset"):
        final.evaluate_once(**args)
    assert not calls


def test_failed_inference_leaves_lock_and_blocks_retries(evaluation_fixture, monkeypatch):
    args, calls, _ = evaluation_fixture

    class BrokenPredictor:
        def __init__(self, _):
            pass

        def predict_frame(self, _):
            raise RuntimeError("interrupted")

    monkeypatch.setattr(final, "BundlePredictor", BrokenPredictor)
    with pytest.raises(RuntimeError, match="interrupted"):
        final.evaluate_once(**args)
    assert not args["output"].exists()
    with pytest.raises(final.FinalEvaluationError, match="bloqueo"):
        final.evaluate_once(**args)


def test_inconsistent_selected_model_is_rejected(evaluation_fixture):
    args, calls, _ = evaluation_fixture
    path = args["experiments_path"]
    summary = json.loads(path.read_text())
    summary["selected"] = "keras_fixed"
    path.write_text(json.dumps(summary))
    with pytest.raises(final.FinalEvaluationError, match="selección"):
        final.evaluate_once(**args)
    assert not calls


def test_previously_frozen_plan_cannot_be_replaced(evaluation_fixture):
    args, calls, _ = evaluation_fixture
    plan_path = args["output"].with_name(args["output"].stem + "_plan.json")
    plan_path.write_text(json.dumps({"selected_before_test": "a different model"}))
    with pytest.raises(final.FinalEvaluationError, match="previamente fijado"):
        final.evaluate_once(**args)
    assert not calls and not args["output"].exists()

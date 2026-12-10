"""Tests for the UCR dataset tslearn/aeon fallback."""

import inspect
from pathlib import Path

import numpy as np
import pytest
from benchopt.benchmark import Benchmark

pytest.importorskip("tslearn")

BENCHMARK_DIR = Path(__file__).parents[2]
Dataset, = Benchmark(BENCHMARK_DIR).check_dataset_patterns(
    ["UCR"], class_only=True
)
ucr = inspect.getmodule(Dataset)


def tslearn_result(n_train, n_test):
    def load(self, dataset_name):
        return (
            np.zeros((n_train, 4, 1)),
            np.array(["a", "b"] * (n_train // 2)),
            np.zeros((n_test, 4, 1)),
            np.array(["a"] * n_test),
        )

    return load


def aeon_result(n_train, n_test):
    def load(name, split, extract_path, load_equal_length, load_no_missing):
        n = n_train if split == "train" else n_test
        return np.zeros((n, 3, 1)), np.array(["a", "b"] * (n // 2))

    return load


def test_tslearn_result_used_directly(monkeypatch):
    monkeypatch.setattr(ucr.UCR_UEA_datasets, "load_dataset", tslearn_result(4, 2))
    X_tr, _, X_te, _ = ucr._load_ucr("ECG5000")
    assert X_tr.shape == (4, 4, 1)
    assert X_te.shape == (2, 4, 1)


def test_aeon_fallback_when_tslearn_returns_none(monkeypatch):
    monkeypatch.setattr(
        ucr.UCR_UEA_datasets, "load_dataset", lambda self, name: (None,) * 4
    )
    monkeypatch.setattr("aeon.datasets.load_classification", aeon_result(537, 536))
    recorded = {}

    def record(name, split, extract_path, load_equal_length, load_no_missing):
        recorded[split] = (extract_path, load_equal_length, load_no_missing)
        return aeon_result(537, 536)(
            name, split, extract_path, load_equal_length, load_no_missing
        )

    monkeypatch.setattr("aeon.datasets.load_classification", record)
    X_tr, _, X_te, _ = ucr._load_ucr("PLAID")
    assert X_tr.shape == (537, 3, 1)
    assert X_te.shape == (536, 3, 1)
    assert set(recorded) == {"train", "test"}
    for extract_path, equal_length, no_missing in recorded.values():
        assert equal_length and no_missing
        assert Path(extract_path).name == "UCR"


def test_get_data_contract_through_fallback(monkeypatch):
    monkeypatch.setattr(
        ucr.UCR_UEA_datasets, "load_dataset", lambda self, name: (None,) * 4
    )
    monkeypatch.setattr("aeon.datasets.load_classification", aeon_result(4, 2))
    data = Dataset.get_instance(dataset_name="PLAID", debug=False).get_data()
    assert data["task"] == "classification"
    assert data["metrics"] == ["accuracy", "balanced_accuracy", "f1_weighted"]
    assert data["n_classes"] == 2
    assert data["X_train"][0].shape == (3, 1)
    assert data["y_train"].tolist() == [0, 1, 0, 1]

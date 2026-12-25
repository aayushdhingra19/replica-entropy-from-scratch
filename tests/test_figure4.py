import json

import numpy as np
import torch

from experiments import figure4

TINY = {
    "code": 4, "sizes": [10, 12, 8, 6, 5, 2], "samples_per_input": 20, "data_noise": 0.01,
    "learning_rate": 0.05, "batch_size": 10, "epochs": {"relu": 6, "hardtanh": 2}, "seed": 1,
}


def test_an_interrupted_run_ends_exactly_like_an_uninterrupted_one(tmp_path, monkeypatch):
    monkeypatch.setattr(figure4, "FULL", TINY)
    figure4.train("relu", folder=tmp_path / "whole")
    for _ in range(3):
        figure4.train("relu", folder=tmp_path / "parts", stop_after=2)
    whole = torch.load(tmp_path / "whole/relu_state.pt", weights_only=True)
    parts = torch.load(tmp_path / "parts/relu_state.pt", weights_only=True)
    assert whole["history"] == parts["history"]
    assert [h["epoch"] for h in whole["history"]] == list(range(7))
    assert all(torch.equal(a, b) for a, b in zip(whole["parameters"], parts["parameters"]))


def test_info_reads_what_train_wrote(tmp_path, monkeypatch):
    monkeypatch.setattr(figure4, "FULL", TINY)
    figure4.train("hardtanh", folder=tmp_path)
    figure4.info("hardtanh", folder=tmp_path, workers=2)
    output = json.loads((tmp_path / "hardtanh.json").read_text())
    assert len(output["epochs"]) == 3
    info = np.array([e["mutual_info"] for e in output["epochs"]])
    assert info.shape == (3, 4) and np.isfinite(info).all()
    # A later layer cannot know more about X than an earlier one (up to the small noise).
    assert (np.diff(info, axis=1) < 0).all()


def test_logged_epochs():
    epochs = sorted(figure4.logged_epochs(1000))
    assert epochs[:21] == list(range(21)) and epochs[-1] == 1000
    assert sorted(figure4.logged_epochs(5)) == list(range(6))

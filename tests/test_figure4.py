import json

import numpy as np
import pytest
import torch

from experiments import figure4
from replica import usv

TINY = {
    "code": 4, "sizes": [10, 12, 8, 6, 5, 2], "samples_per_input": 20, "data_noise": 0.01, "training_noise": 0.0,
    "learning_rate": 0.05, "batch_size": 10, "epochs": {"relu": 6, "hardtanh": 1}, "seed": 1,
}


def test_an_interrupted_run_ends_exactly_like_an_uninterrupted_one(tmp_path, monkeypatch):
    monkeypatch.setattr(figure4, "FULL", TINY)
    figure4.train("relu", tmp_path / "whole")
    for _ in range(3):
        figure4.train("relu", tmp_path / "parts", stop_after=2)
    whole = torch.load(tmp_path / "whole/relu_state.pt", weights_only=True)
    parts = torch.load(tmp_path / "parts/relu_state.pt", weights_only=True)
    assert whole["history"] == parts["history"]
    assert len(whole["spectra"]) == len(parts["spectra"]) == 7
    for a, b in zip(whole["spectra"], parts["spectra"]):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert [h["epoch"] for h in whole["history"]] == list(range(7))
    assert all(torch.equal(a, b) for a, b in zip(whole["parameters"], parts["parameters"]))


def test_info_reads_what_train_wrote(tmp_path, monkeypatch):
    monkeypatch.setattr(figure4, "FULL", TINY)
    figure4.train("hardtanh", tmp_path)
    figure4.info("hardtanh", tmp_path, workers=2)
    output = json.loads((tmp_path / "hardtanh.json").read_text())
    assert len(output["epochs"]) == 2
    info = np.array([e["mutual_info"] for e in output["epochs"]])
    assert info.shape == (2, 4) and np.isfinite(info).all()
    # A later layer cannot know more about X than an earlier one (up to the small noise).
    assert (np.diff(info, axis=1) < 0).all()


def test_logged_epochs():
    epochs = sorted(figure4.logged_epochs(1000))
    assert epochs[:21] == list(range(21)) and epochs[-1] == 1000
    assert sorted(figure4.logged_epochs(5)) == list(range(6))


def test_information_of_a_linear_chain_is_the_exact_one_about_x():
    # About the noisy inputs X, not about the code behind them.
    config = {"code": 60, "sizes": [150, 300, 150, 100, 60, 2], "data_noise": 0.01,
              "activations": ["linear"] * 4}
    generator = torch.Generator().manual_seed(0)
    decoder = usv.gaussian_weights(150, 60, generator)
    network = usv.USVNetwork(config["sizes"], config["activations"], generator, dtype=torch.float64)
    s_decoder = np.linalg.svd(decoder.numpy(), compute_uv=False)
    found = figure4._information((config, s_decoder, network.singular_values()))["mutual_info"]
    covariance, exact = decoder.numpy() @ decoder.numpy().T + 0.01 * np.eye(150), []
    for l in range(4):
        W = network.weight(l).numpy()
        covariance = W @ covariance @ W.T
        exact.append(np.linalg.slogdet(covariance / 1e-5 + np.eye(len(W)))[1] / 2 / 60)
    assert found == pytest.approx(exact, abs=0.03)
    config["activations"] = ["linear", "relu"] * 2
    relu = figure4._information((config, s_decoder, network.singular_values()))["mutual_info"]
    assert relu[1] < 0.8 * found[1]


def test_training_learns_and_is_tested_on_other_data(tmp_path, monkeypatch):
    small = TINY | {"code": 5, "sizes": [30, 40, 30, 20, 10, 2], "samples_per_input": 200,
                    "batch_size": 20, "epochs": {"relu": 8, "hardtanh": 8}}
    monkeypatch.setattr(figure4, "FULL", small)
    figure4.train("hardtanh", tmp_path)
    state = torch.load(tmp_path / "hardtanh_state.pt", weights_only=True)
    last = state["history"][-1]
    assert last["test_accuracy"] > 0.9 and last["test_accuracy"] > state["history"][0]["test_accuracy"]
    assert last["test_loss"] != last["train_loss"]
    assert len(state["spectra"]) == len(state["history"]) == 9
    # Other settings must not continue this run.
    with pytest.raises(SystemExit):
        figure4.train("hardtanh", tmp_path, noisy=True)


def test_noise_option_only_changes_the_training_data():
    clean, noisy = figure4.settings("relu"), figure4.settings("relu", noisy=True)
    assert clean.pop("training_noise") == 0 and noisy.pop("training_noise") == 0.01
    assert clean == noisy and clean["data_noise"] == 0.01

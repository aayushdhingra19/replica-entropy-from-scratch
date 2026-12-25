"""Figure 4: mutual information while a deep nonlinear network learns to classify.

A code Y ~ N(0, 1) generates inputs X = W Y + noise, and the network has to find the sign of
the first entry of Y. Training only stores the singular values of the weights:

    python -m experiments.figure4 train relu
    python -m experiments.figure4 train hardtanh

It saves its state regularly, and the same command continues an interrupted run. Entropies
are computed from the stored values afterwards:

    python -m experiments.figure4 info relu
    python -m experiments.figure4 info hardtanh

The paper describes inputs with a noise of variance 0.01. Its results are only possible without
it (see REQUIREMENTS.md), so by default the noise is left out of the training data. It stays in
the entropy calculation, as in the paper. `--noisy` trains on inputs with the noise.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from replica import usv
from replica.channels import LINEAR
from replica.entropy import Layer, all_layers
from replica.spectrum import Spectrum

FULL = {
    "code": 100,
    "sizes": [500, 1000, 500, 250, 100, 2],
    "samples_per_input": 500,  # for training, and again for testing
    "data_noise": 0.01,  # assumed when entropies are computed
    "training_noise": 0.0,  # actually added to the training and test inputs
    "learning_rate": 0.01,
    "batch_size": 100,
    # The paper's hardtanh run took 2500 epochs, at a learning rate that must have been 0.001.
    "epochs": {"relu": 1000, "hardtanh": 250},
    "seed": 0,
}
QUICK = FULL | {
    "code": 20,
    "sizes": [100, 200, 100, 50, 20, 2],
    "samples_per_input": 200,
    "epochs": {"relu": 100, "hardtanh": 100},
}
MI_NOISE = 1e-5


def settings(name, quick=False, noisy=False):
    chosen = QUICK if quick else FULL
    if noisy:
        chosen = chosen | {"training_noise": chosen["data_noise"]}
    return chosen | {
        "activations": ["linear", name, "linear", name],
        "epochs": chosen["epochs"][name],
    }


def logged_epochs(epochs):
    """Every epoch at first, then further and further apart."""
    early = np.arange(min(epochs, 20) + 1)
    late = np.linspace(min(epochs, 20) ** 0.5, epochs**0.5, 70) ** 2
    return set(np.unique(np.concatenate([early, late.round()]).astype(int)).tolist())


def save_atomically(path, save):
    """Write to a second file first, so that an interruption never leaves half a file."""
    temporary = path.with_name(path.name + ".part")
    with open(temporary, "wb") as file:
        save(file)
    os.replace(temporary, path)


def train(name, folder, quick=False, noisy=False, stop_after=None):
    """Train to the last epoch, or for `stop_after` more epochs."""
    # A confident network has gradients below 1e-38. Processors handle such numbers up to ten
    # times more slowly, and rounding them to 0 changes nothing that matters.
    torch.set_flush_denormal(True)
    config = settings(name, quick, noisy)
    folder.mkdir(parents=True, exist_ok=True)
    state_file = folder / f"{name}_state.pt"
    generator = torch.Generator().manual_seed(config["seed"])
    sizes = config["sizes"]

    # Rebuilding the data from the seed is cheaper than storing it.
    decoder = usv.gaussian_weights(sizes[0], config["code"], generator)
    samples = config["samples_per_input"] * sizes[0]
    network = usv.USVNetwork(sizes, config["activations"], generator)
    x, y = usv.classification_data(decoder, samples, config["training_noise"], generator)
    x = network.rotate(x)
    x_test, y_test = usv.classification_data(decoder, samples, config["training_noise"], generator)
    x_test = network.rotate(x_test)

    epoch, history, spectra = 0, [], []
    if state_file.exists():
        state = torch.load(state_file, weights_only=True)
        if state["config"] != config:
            raise SystemExit(f"{state_file} belongs to a run with other settings; move it away first")
        epoch, history = state["epoch"], state["history"]
        spectra = [[s.numpy() for s in row] for row in state["spectra"]]
        with torch.no_grad():
            for parameter, value in zip(network.parameters, state["parameters"]):
                parameter.copy_(value)
        generator.set_state(state["generator"])

    log_at = logged_epochs(config["epochs"])
    last = config["epochs"] if stop_after is None else min(epoch + stop_after, config["epochs"])

    def log():
        train_loss, train_accuracy = usv.evaluate(network, x, y)
        test_loss, test_accuracy = usv.evaluate(network, x_test, y_test)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "test_loss": test_loss,
            "train_accuracy": train_accuracy, "test_accuracy": test_accuracy,
        })
        spectra.append(network.singular_values())
        print(f"{name} epoch {epoch}: test loss {test_loss:.4f}, accuracy {test_accuracy:.4f}, "
              f"{time.time() - started:.0f} s", flush=True)

    def save():
        state = {
            "config": config, "epoch": epoch, "history": history,
            "spectra": [[torch.from_numpy(s) for s in row] for row in spectra],
            "parameters": [p.detach().clone() for p in network.parameters],
            "generator": generator.get_state(),
        }
        save_atomically(state_file, lambda file: torch.save(state, file))

    started = time.time()
    if not history:
        log()
    while epoch < last:
        usv.train_epoch(network, x, y, config["learning_rate"], config["batch_size"], generator)
        epoch += 1
        if epoch in log_at:
            log()
        if epoch in log_at or epoch % 10 == 0 or epoch == last:
            save()

    if epoch == config["epochs"]:
        s_decoder = np.linalg.svd(decoder.numpy(), compute_uv=False)
        arrays = {f"layer{l + 1}": np.array([row[l] for row in spectra], dtype=np.float32)
                  for l in range(len(sizes) - 2)}
        save_atomically(folder / f"{name}_spectra.npz",
                        lambda file: np.savez_compressed(file, decoder=s_decoder, **arrays))
        text = json.dumps({"config": config, "history": history}, indent=1) + "\n"
        save_atomically(folder / f"{name}_training.json", lambda file: file.write(text.encode()))


def _information(task):
    config, decoder, singular_values = task
    sizes = config["sizes"]
    first = Layer(Spectrum.of_singular_values(decoder, sizes[0], config["code"]), LINEAR,
                  config["data_noise"])
    chain = [first] + usv.network_layers(sizes, config["activations"], singular_values)
    results = all_layers(chain, MI_NOISE, first=2)
    return {"mutual_info": [r.mutual_info for r in results],
            "entropy": [r.entropy for r in results],
            "converged": all(r.converged for r in results)}


def info(name, folder, workers=4):
    if not (folder / f"{name}_training.json").exists():
        raise SystemExit(f"no finished training run for {name} in {folder}")
    training = json.loads((folder / f"{name}_training.json").read_text())
    config, history = training["config"], training["history"]
    with np.load(folder / f"{name}_spectra.npz") as stored:
        decoder = stored["decoder"]
        layers = [stored[f"layer{l + 1}"].astype(float) for l in range(len(config["sizes"]) - 2)]
    tasks = [(config, decoder, row) for row in zip(*layers, strict=True)]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        results = list(pool.map(_information, tasks))
    if not all(entry["converged"] for entry in results):
        print("warning: some epochs did not converge")
    output = {
        "config": config, "mi_noise": MI_NOISE, "unit": "nats per entry of the code",
        "epochs": [entry | result for entry, result in zip(history, results, strict=True)],
    }
    (folder / f"{name}.json").write_text(json.dumps(output, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["train", "info"])
    parser.add_argument("activation", choices=["relu", "hardtanh"])
    parser.add_argument("--quick", action="store_true", help="a five times narrower network")
    parser.add_argument("--noisy", action="store_true", help="add the noise to the training inputs")
    parser.add_argument("--stop-after", type=int, help="pause after this many epochs")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = Path("runs/figure4" + "_quick" * args.quick + "_noisy" * args.noisy)
    torch.set_num_threads(args.threads)
    if args.step == "train":
        train(args.activation, folder, args.quick, args.noisy, args.stop_after)
    else:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        info(args.activation, folder)


if __name__ == "__main__":
    main()

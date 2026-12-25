"""Figure 3: a linear student learns a linear teacher, and the replica formula is compared
with the exact mutual information after every logged epoch.

    python -m experiments.figure3 --width 100 200 400 800

Every run has its own file. Runs that are already finished are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from replica import usv
from replica.entropy import all_layers

CONFIG = {
    "outputs": 4,
    "hidden_layers": 3,
    "samples_per_input": 100,  # for training, and again for testing
    "target_noise": 0.01,
    "learning_rate": 0.01,
    "batch_size": 50,
    "epochs": 150,
}
MI_NOISE = 1e-5


def exact_mutual_info(network):
    """I(X; T_l) of every hidden layer: T_l is Gaussian, with the weights W_l ... W_1. The outer
    orthogonal factors do not change singular values, so they are left out."""
    singular_values = [torch.from_numpy(s) for s in network.singular_values()]
    product, values = torch.diag(singular_values[0]), []
    for l, s in enumerate(singular_values):
        if l > 0:
            product = s[:, None] * ((network.V[l].double() @ network.U[l - 1].double()) @ product)
        squares = torch.linalg.eigvalsh(product @ product.T).clamp(min=0)
        values.append(0.5 * torch.log1p(squares / MI_NOISE).sum().item() / network.sizes[0])
    return values


def run(width, seed, config=CONFIG):
    generator = torch.Generator().manual_seed(1000 * width + seed)
    sizes = [width] * (config["hidden_layers"] + 1) + [config["outputs"]]
    names = ["linear"] * config["hidden_layers"]
    teacher = usv.gaussian_weights(config["outputs"], width, generator)
    network = usv.USVNetwork(sizes, names, generator)
    samples = config["samples_per_input"] * width
    x, y = usv.regression_data(teacher, samples, config["target_noise"], generator)
    x_test, y_test = usv.regression_data(teacher, samples, config["target_noise"], generator)
    x, x_test = network.rotate(x), network.rotate(x_test)

    log_at = set(np.unique(np.linspace(0, config["epochs"] ** 0.5, 25) ** 2 // 1).astype(int).tolist())
    epochs = []
    for epoch in range(config["epochs"] + 1):
        if epoch > 0:
            usv.train_epoch(network, x, y, config["learning_rate"], config["batch_size"], generator)
        if epoch in log_at or epoch == config["epochs"]:
            results = all_layers(usv.network_layers(sizes, names, network.singular_values()), MI_NOISE)
            epochs.append({
                "epoch": epoch,
                "train_loss": usv.evaluate(network, x, y)[0],
                "test_loss": usv.evaluate(network, x_test, y_test)[0],
                "replica": [r.mutual_info for r in results],
                "exact": exact_mutual_info(network),
                "converged": all(r.converged for r in results),
            })
    return {"width": width, "seed": seed, "epochs": epochs}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=int, nargs="+", default=[100, 200, 400, 800])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    folder = Path("runs/figure3")
    folder.mkdir(parents=True, exist_ok=True)
    for width in args.width:
        for seed in range(args.seeds):
            path = folder / f"width{width}_seed{seed}.json"
            if path.exists() and json.loads(path.read_text())["config"] == CONFIG:
                print(f"width {width} seed {seed}: already finished")
                continue
            started = time.time()
            result = run(width, seed)
            part = path.with_name(path.name + ".part")  # an interruption must not leave half a file
            part.write_text(json.dumps({"config": CONFIG} | result, indent=1) + "\n")
            part.replace(path)
            last = result["epochs"][-1]
            errors = np.array([np.subtract(e["replica"], e["exact"]) for e in result["epochs"]])
            print(f"width {width} seed {seed}: test loss {last['test_loss']:.5f}, largest error per "
                  f"layer {np.abs(errors).max(0).round(6)}, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()

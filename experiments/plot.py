"""Draw the figures from saved results.

    python -m experiments.plot                 (from results/)
    python -m experiments.plot --folder runs   (from your own runs)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY = "#191919", "#999999"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False, "savefig.dpi": 160,
})
NETWORKS = {"linear": "Linear", "hardtanh": "Hardtanh", "relu": "ReLU"}


def _by_sigma(points, network, key, layer):
    """Sigmas, and the mean over trials."""
    chosen = [p for p in points if p["network"] == network]
    sigmas = sorted({p["sigma"] for p in chosen})
    return sigmas, [np.mean([p[key][layer] for p in chosen if p["sigma"] == s]) for s in sigmas]


def figure2(data):
    points = data["points"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, layout="constrained")
    for column, network in enumerate(NETWORKS):
        for layer in range(2):
            ax = axes[layer, column]
            sigmas, exact = _by_sigma(points, "linear", "exact", layer)
            style = {"color": INK, "lw": 4, "alpha": 0.35} if network == "linear" else {"color": GREY, "lw": 1.2}
            label = "exact" if network == "linear" else "linear network, exact"
            ax.plot(sigmas, exact, **style, label=label)
            if network == "relu":
                ax.plot(sigmas, np.array(exact) / 2, color=GREY, lw=1.2, ls=":", label="half of that")
            for key, name, color, marker in (
                ("kraskov", "Kraskov et al.", AQUA, "s"),
                ("kolchinsky", "Kolchinsky et al.", ORANGE, "^"),
                ("replica", "replica formula", BLUE, "o"),
            ):
                ax.plot(*_by_sigma(points, network, key, layer), marker=marker, color=color, label=name)
            ax.set_xscale("log")
            if layer == 0:
                ax.set_title(NETWORKS[network])
                ax.legend(fontsize=8)
            else:
                ax.set_xlabel("weight scale σ")
        axes[0, 0].set_ylabel("H(T₁), nats per input")
        axes[1, 0].set_ylabel("H(T₂), nats per input")
    return fig


def figure2_information(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True, layout="constrained")
    for layer, ax in enumerate(axes):
        for (network, name), color, marker in zip(NETWORKS.items(), (BLUE, ORANGE, AQUA), "o^s"):
            ax.plot(*_by_sigma(data["points"], network, "mutual_info", layer), color=color,
                    marker=marker, label=name)
        ax.set(xscale="log", xlabel="weight scale σ", title=f"I(X; T{'₁₂'[layer]})")
    axes[0].set_ylabel("nats per input")
    axes[0].legend()
    return fig


def figure3(runs):
    widths = sorted({r["width"] for r in runs})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    shown = next(r for r in runs if r["width"] == widths[-1])
    epochs = [e["epoch"] for e in shown["epochs"]]
    axes[0].plot(epochs, [e["train_loss"] for e in shown["epochs"]], color=ORANGE, label="training")
    axes[0].plot(epochs, [e["test_loss"] for e in shown["epochs"]], color=BLUE, ls="--", label="test")
    axes[0].axhline(shown["config"]["target_noise"], color=GREY, lw=1, label="label noise")
    axes[0].set(yscale="log", xlabel="epoch", title=f"Squared error, width {widths[-1]}")
    axes[0].legend()
    for layer, (color, marker) in enumerate(((BLUE, "o"), (ORANGE, "^"), (AQUA, "s"))):
        axes[1].plot(epochs, [e["exact"][layer] for e in shown["epochs"]], color=INK, lw=1,
                     label="exact" if layer == 2 else None)
        axes[1].plot(epochs, [e["replica"][layer] for e in shown["epochs"]], ls="", marker=marker,
                     ms=4, color=color, label=f"replica, layer {layer + 1}")
        if layer > 0:  # the first layer is exact by construction
            errors = [np.mean([np.square(e["replica"][layer] - e["exact"][layer])
                               for r in runs if r["width"] == w for e in r["epochs"]]) for w in widths]
            axes[2].plot(widths, errors, color=color, marker=marker, label=f"layer {layer + 1}")
    axes[1].set(xlabel="epoch", title=f"I(X; T), width {widths[-1]}, nats per input")
    axes[2].set(xscale="log", yscale="log", xlabel="width", title="Mean squared error of the replica formula")
    axes[2].set_xticks(widths, widths)
    axes[2].minorticks_off()
    axes[1].legend(fontsize=8)
    axes[2].legend()
    return fig


def figure4(runs):
    fig, axes = plt.subplots(len(runs), 6, figsize=(14, 2.6 * len(runs)), layout="constrained",
                             squeeze=False)
    for row, (name, data) in zip(axes, runs.items()):
        history = data["epochs"]
        epochs = [e["epoch"] for e in history]
        for ax, quantity in zip(row, ("loss", "accuracy")):
            ax.plot(epochs, [e[f"train_{quantity}"] for e in history], color=ORANGE, label="training")
            ax.plot(epochs, [e[f"test_{quantity}"] for e in history], color=BLUE, ls="--", label="test")
            ax.set_title(f"{NETWORKS[name]} network: {quantity}")
        row[0].legend()
        for layer, ax in enumerate(row[2:]):
            ax.plot(epochs, [e["mutual_info"][layer] for e in history], color=BLUE)
            ax.set_title(f"I(X; T{'₁₂₃₄'[layer]}), {data['config']['activations'][layer]}")
        for ax in row:
            ax.set_xlabel("epoch")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=Path("results"))
    folder = parser.parse_args().folder

    def read(path):
        return json.loads(path.read_text())

    def save(fig, path):
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)

    for suffix in ("", "_quick", "_noisy", "_quick_noisy"):
        source = folder / f"figure2{suffix}"
        if (source / "figure2.json").exists():
            data = read(source / "figure2.json")
            save(figure2(data), source / "entropy.png")
            save(figure2_information(data), source / "mutual_info.png")
        source = folder / f"figure4{suffix}"
        runs = {name: read(source / f"{name}.json") for name in ("relu", "hardtanh")
                if (source / f"{name}.json").exists()}
        if runs:
            save(figure4(runs), source / "training.png")
    runs = [read(path) for path in sorted((folder / "figure3").glob("width*.json"))]
    if runs:
        save(figure3(runs), folder / "figure3" / "linear.png")


if __name__ == "__main__":
    main()

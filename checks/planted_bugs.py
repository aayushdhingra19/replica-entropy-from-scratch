"""Plant one bug at a time in a copy of the code and see whether the tests notice.

    python -m checks.planted_bugs
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUGS = [  # file, correct code, wrong code
    ("replica/channels.py", "high * _pdf(high)", "low * _pdf(high)"),
    ("replica/channels.py", "ndtr(-low) - ndtr(-high)", "ndtr(low) - ndtr(high)"),
    ("replica/channels.py", "s = np.sqrt(V + noise)\n        w, weight", "s = np.sqrt(V)\n        w, weight"),
    ("replica/channels.py", "sd = np.sqrt(max(rho - V, 0.0))", "sd = np.sqrt(rho)"),
    ("replica/channels.py", "entropy[some] -= m0[some] * np.log(m0[some])", "pass"),
    ("replica/channels.py", "info += m2 / s**2", "info += m0 / s**2"),
    ("replica/channels.py", "np.log(2 * np.pi * np.e / A)\n", "np.log(2 * np.pi / A)\n"),
    ("replica/channels.py", "total / s2**2", "total / V**2"),
    ("replica/channels.py", "2 * centre * c * m1 + ", ""),
    ("replica/channels.py", "Piece(1, _INF, 0.0, 1.0)", "Piece(1, _INF, 0.0, -1.0)"),
    ("replica/channels.py", "+ p.offset**2 * m0", ""),
    ("replica/spectrum.py", "+ self.unused_inputs / left", ""),
    ("replica/spectrum.py", "(self.eigenvalues / (left + right)) / self.alpha", "(self.eigenvalues / (left + right))"),
    ("replica/spectrum.py", " + self.unused_inputs * np.log(left)", ""),
    ("replica/spectrum.py", "rest = self.unused_outputs +", "rest ="),
    ("replica/spectrum.py", "return cls(s**2,", "return cls(s,"),
    ("replica/spectrum.py", "weights * min(1.0, alpha) / weights.sum()", "weights / weights.sum()"),
    ("replica/entropy.py", "layer.spectrum.mean * moment / layer.spectrum.alpha", "layer.spectrum.mean * moment"),
    ("replica/entropy.py", "second_moment(rho[-1] + layer.noise)\n    return", "second_moment(rho[-1])\n    return"),
    ("replica/entropy.py", "layer.spectrum.alpha * np.log(rest)", "np.log(rest)"),
    ("replica/entropy.py", "alpha_total[l] / 2 *", "0.5 *"),
    ("replica/entropy.py", "alpha_total[l + 1] * mutual", "alpha_total[l] * mutual"),
    ("replica/entropy.py", "phi = 0.5 * np.log1p(input_variance *", "phi = 0.5 * np.log1p("),
    ("replica/entropy.py", "min(runs, key", "max(runs, key"),
    ("replica/entropy.py", "outputs * layers[-1]", "layers[-1]"),
    ("replica/entropy.py", ".output(0.0, rho[-1], noise + layers[-1].noise)", ".output(1e-3, rho[-1], noise + layers[-1].noise)"),
    ("replica/entropy.py", "noise = noise + layers[-1].noise", "pass"),
    ("replica/entropy.py", "for cut in range(L + 1)", "for cut in (0, L)"),
    ("replica/entropy.py", "if any(layer.spectrum.mean == 0 for layer in layers)", "if False"),
    ("replica/linear.py", "(outputs - len(s)) * np.log(noise)", "0"),
    ("replica/estimators.py", "np.diag(np.full(len(distances), np.inf))", "0"),
    ("replica/estimators.py", "np.partition(distances, k, axis=1)[:, k]", "np.partition(distances, k, axis=1)[:, k - 1]"),
    ("replica/estimators.py", "np.log(2 * radius)", "np.log(radius)"),
    ("replica/estimators.py", '"chebyshev"', '"euclidean"'),
    ("replica/estimators.py", "_fitted_variance(distances, d) + noise", "_fitted_variance(distances, d)"),
    ("replica/usv.py", "scale / inputs**0.5", "scale / outputs**0.5"),
    ("replica/usv.py", "(self.V[l + 1] @ self.U[l]).T if", "(self.V[l + 1] @ self.U[l]) if"),
    ("replica/usv.py", "h * self.s[l]\n", "h * self.s[l].abs().sqrt()\n"),
    ("replica/usv.py", "y + noise**0.5", "y + noise"),
    ("replica/usv.py", "x += noise**0.5", "x += noise"),
    ("replica/usv.py", "code[:, 0] > 0", "code[:, 1] > 0"),
    ("replica/usv.py", "parameter -= lr * gradient", "parameter += lr * gradient"),
    ("replica/usv.py", "torch.randperm(len(x), generator=generator)", "torch.arange(len(x))"),
    ("replica/usv.py", ".item() * len(targets)", ".item() * batch_size"),
    ("replica/usv.py", "return self.s + [self.last]", "return self.s"),
    ("replica/usv.py", "generator, scale)\n        self.last =", "generator, scale * 2)\n        self.last ="),
    ("replica/usv.py", "return F.mse_loss(outputs, targets)", "return F.mse_loss(outputs, targets, reduction='sum')"),
    ("replica/usv.py", "Spectrum.of_singular_values(s, outputs, inputs), ACTIVATIONS[name]", "Spectrum.of_singular_values(s, outputs, inputs), ACTIVATIONS['linear']"),
    ("experiments/figure2.py", "hidden = channel(z)", "hidden = noisy"),
    ("experiments/figure2.py", "np.sqrt(NOISE) * rng", "NOISE * rng"),
    ("experiments/figure3.py", "network.U[l - 1]", "network.U[l]"),
    ("experiments/figure4.py", "config[\"data_noise\"])\n    chain", "0.0)\n    chain"),
    ("experiments/figure4.py", "MI_NOISE = 1e-5", "MI_NOISE = 1e-3"),
    ("experiments/figure4.py", "x_test = network.rotate(x_test)", "x_test = x_test[:, :x.shape[1]]"),
    ("experiments/figure4.py", "usv.evaluate(network, x_test, y_test)", "usv.evaluate(network, x, y)"),
    ("experiments/figure4.py", "if state[\"config\"] != config:", "if False:"),
    ("experiments/figure4.py", "spectra = [[s.numpy() for s in row] for row in state[\"spectra\"]]", "pass"),
    ("experiments/figure4.py", "generator.set_state(state[\"generator\"])", "pass"),
    ("experiments/figure4.py", "MI_NOISE, first=2)", "MI_NOISE, first=1)"),
]


def caught(bug):
    """Name of the first failing test, or None if the bug survives."""
    file, right, wrong = bug
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "copy"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "results", "__pycache__"))
        source = (copy / file).read_text()
        if source.count(right) != 1:
            raise SystemExit(f"{file}: expected exactly one occurrence of {right!r}")
        (copy / file).write_text(source.replace(right, wrong))
        environment = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        run = subprocess.run([sys.executable, "-m", "pytest", "-qx", "-p", "no:cacheprovider", "tests"],
                             cwd=copy, capture_output=True, text=True, env=environment)
    if run.returncode == 0:
        return None
    failures = [line for line in run.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    return failures[0].split(" - ")[0].split("::")[-1] if failures else "tests crashed"


def main(workers=4):
    missed = 0
    with ThreadPoolExecutor(workers) as pool:
        for (file, right, wrong), test in zip(BUGS, pool.map(caught, BUGS)):
            missed += test is None
            change = f"{right.strip()!r} -> {wrong.strip()!r}"
            print(f"{'MISSED' if test is None else 'caught'}  {file}: {change}  [{test}]", flush=True)
    print(f"{len(BUGS) - missed} of {len(BUGS)} caught")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))

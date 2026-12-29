"""Shared band-power intervention; run with ajile Python."""

from pathlib import Path
import sys
import numpy as np
from itertools import permutations, combinations
import joblib
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

root = Path(__file__).resolve().parents[1]
out = root / "docs"
base = root / "outputs/multiday"
sys.path.insert(0, str(base / "scripts"))
from ajile_dataset import AJILEDataset
from run_baselines import features
from motor_models import tokens, FastEEGNet, IND


def read(split):
    ds = AJILEDataset(split, task="detection", lag_ms=None)
    return torch.stack([ds[i]["x"] for i in range(len(ds))]), ds.rows


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    train, _ = read("train")
    test, meta = read("cross_day")
    y = meta.label.to_numpy()
    x = torch.cat([train, test])
    bands = np.concatenate([features(b.numpy()) for b in x.split(32)])
    phys = bands[len(train) :].reshape(-1, 64, 5).mean(1)[:, [1, 2, 4]]
    models = ["LR", "LDA", "EEGNet", "IND"]
    folder = base / "outputs/experiment1"
    linear = [joblib.load(folder / "baselines" / (m + ".joblib")) for m in models[:2]]
    nets = [FastEEGNet(), IND()]
    for net, m in zip(nets, models[2:]):
        net.load_state_dict(
            torch.load(
                folder / "deep" / (m + "_17.pt"), map_location="cpu", weights_only=True
            )
        )
        net.eval()

    def predict(raw):
        feat = features(raw)
        t = torch.tensor(raw, dtype=torch.float32)
        scores = [m.decision_function(feat) for m in linear]
        for net, z in zip(nets, [t, tokens(t)]):
            l = net(z)
            scores.append((l[:, 1] - l[:, 0]).numpy())
        return np.array(scores).T, feat.reshape(-1, 64, 5).mean(1)[:, [1, 2, 4]]

    coords = bands.reshape(-1, 64, 5).mean(1)[:, [1, 2, 4]]
    lo = np.floor(coords.min(0) * 5) / 5
    hi = np.ceil(coords.max(0) * 5) / 5
    print(lo, hi, flush=True)
    freq = np.fft.rfftfreq(1000, 0.002)

    def basis(i):
        ft = np.fft.rfft(train[i].numpy().astype(float))
        parts = np.stack(
            [
                np.fft.irfft(ft * ((freq >= a) & (freq < b)))
                for a, b in [(8, 13), (13, 30), (70, 150)]
            ]
        )
        return np.concatenate([(train[i].numpy() - parts.sum(0))[None], parts])

    def raw_windows(i, target):
        b = basis(i).reshape(4, -1)
        delta = target - coords[i]
        for step in range(7):
            raw = (np.c_[np.ones(len(delta)), np.exp(delta / 2)] @ b).reshape(
                -1, 64, 1000
            )
            err = target - features(raw).reshape(-1, 64, 5).mean(1)[:, [1, 2, 4]]
            if abs(err).max() < 1e-4:
                break
            delta += err
        return raw

    # Use the training window closest to the median in scaled band coordinates.
    tr = coords[: len(train)]
    idx = np.argmin(np.linalg.norm((tr - np.median(tr, 0)) / (hi - lo), axis=1))
    N = 15
    grid = np.stack(np.meshgrid(*np.linspace(lo, hi, N).T, indexing="ij"), -1).reshape(
        -1, 3
    )
    results = []
    error = 0
    for j in range(0, len(grid), 16):
        g = grid[j : j + 16]
        raw = raw_windows(idx, g).astype("float32")
        s, p = predict(raw)
        error = max(error, abs(p - g).max())
        results.append(s)
        if j % 800 == 0:
            print(j, error)
    assert error < 0.001
    scores = np.vstack(results)
    print("max error", error, "reference", idx)
    n = N
    palette = ["#1455ac", "#c37806", "#973cb2", "#008670"]
    labels = ["Alpha (8–13 Hz)", "Beta (13–30 Hz)", "High gamma (70–150 Hz)"]

    # Six tetrahedra per grid cell. Interpolate zero crossings along edges.
    def surface(values):
        starts = np.arange(n**3).reshape(n, n, n)[:-1, :-1, :-1].ravel()
        cells = np.vstack(
            [
                starts[:, None] + np.cumsum([0, *step])
                for step in permutations([1, n, n * n])
            ]
        )
        triangles = []
        for size in (1, 2, 3):
            for pos in combinations(range(4), size):
                mask = np.isin(np.arange(4), pos)
                t = cells[((values[cells] >= 0) == mask).all(1)]
                if not len(t):
                    continue

                def edge(i, j):
                    a, b = t[:, i], t[:, j]
                    return (
                        grid[a]
                        + (grid[b] - grid[a])
                        * (values[a] / (values[a] - values[b]))[:, None]
                    )

                p = [edge(i, j) for i in pos for j in np.where(~mask)[0]]
                triangles.append(np.stack(p[:3], 1))
                if size == 2:
                    triangles.append(np.stack(p[1:], 1))
        return np.vstack(triangles)

    meshes = [surface(v) for v in scores.T]
    for combined in (True, False):
        fig = plt.figure(figsize=(10, 9) if combined else (13, 12))
        for j in range(1 if combined else 4):
            ax = fig.add_subplot(
                111 if combined else 221 + j, projection="3d", computed_zorder=False
            )
            for i in range(4) if combined else [j]:
                ax.add_collection3d(
                    Poly3DCollection(
                        meshes[i],
                        facecolors=palette[i],
                        alpha=0.33,
                        edgecolors=palette[i] + "38",
                        linewidths=0.18,
                    )
                )
            for k, col in enumerate(["#192f48", "#e44032"]):
                ax.scatter(
                    *phys[y == k].T,
                    color=col,
                    s=24,
                    edgecolors="white",
                    lw=0.55,
                    depthshade=False,
                    zorder=6,
                )
            for axis, label, a, b in zip(
                [ax.xaxis, ax.yaxis, ax.zaxis], labels, lo, hi
            ):
                axis.set_ticks(np.linspace(a, b, 5))
                axis.set_label_text(label)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
            ax.view_init(23, -55)
            if not combined:
                ax.set_title(models[j], color=palette[j], weight="bold", fontsize=17)
        handles = (
            [Line2D([], [], color=c, lw=6, label=m) for c, m in zip(palette, models)]
            if combined
            else []
        )
        handles += [
            Line2D([], [], color=c, marker="o", ls="", label=m)
            for c, m in zip(["#192f48", "#e44032"], ["Rest", "Movement"])
        ]
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            frameon=False,
            fontsize=12,
        )
        fig.suptitle(
            "Decision boundaries in shared band-power coordinates",
            fontsize=19,
            weight="bold",
            color="#192f48",
        )
        fig.subplots_adjust(
            left=0.03, right=0.96, bottom=0.1, top=0.88, wspace=0.02, hspace=0.16
        )
        fig.text(
            0.5,
            0.03,
            f"Axes: mean log power across 64 channels, ln(P / 1 µV²). Surfaces: one training window with adjusted band gains.\nDots: {len(y)} real cross-day windows. Their position relative to a surface does not determine their full-model prediction.",
            ha="center",
            fontsize=10,
        )
        fig.savefig(
            out / ("SharedBands.png" if combined else "SharedPanels.png"), dpi=210
        )
        plt.close(fig)


if __name__ == "__main__":
    main()

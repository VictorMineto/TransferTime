"""Blind channel signatures. No test scores enter this module."""

import numpy as np, pandas as pd
from scipy.signal import welch
from scipy.spatial.distance import jensenshannon, cdist
from scipy.stats import wasserstein_distance
from ..data import bounds, windows, norm, L, save, sha

methods = ["acf", "spectral", "wasserstein", "dtw", "kernel"]


def standard(x):
    return (x - x.mean()) / max(x.std(), 1e-8)


def signature(df, p):
    w, idx, _ = windows(df, p)
    sample = norm(w[:, np.linspace(0, len(idx) - 1, 12, dtype=int)])[0][
        :, :, :L
    ].astype(float)
    out = []
    for c, z in zip(df, sample):
        lo, a, _ = bounds(len(df), p)
        x = df[c].values[lo - L : a]
        # Retain contiguous finite segments for Welch and lag products.
        u = (x - np.nanmean(x)) / max(np.nanstd(x), 1e-8)
        ac = np.array([np.nanmean(u[i:] * u[:-i]) for i in range(1, 49)])
        seg = np.lib.stride_tricks.sliding_window_view(u, 96)[::48]
        seg = seg[np.isfinite(seg).all(1)]
        ps = welch(seg, nperseg=96, fs=1)[1].mean(0) + 1e-15
        diff = np.diff(x)
        diff = standard(diff[np.isfinite(diff)])
        out.append((ac, ps / ps.sum(), np.quantile(diff, np.linspace(0, 1, 257)), z))
    return out


def dtw(x, y):
    # Vectorized over matched window pairs.
    n = x.shape[-1]
    a = np.full((*x.shape[:-1], n + 1, n + 1), np.inf)
    a[..., 0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - 4), min(n, i + 4) + 1):
            a[..., i, j] = abs(x[..., i - 1] - y[..., j - 1]) + np.minimum(
                np.minimum(a[..., i - 1, j], a[..., i, j - 1]), a[..., i - 1, j - 1]
            )
    return a[..., -1, -1].mean(-1) / n


def distance(s, t):
    pairs = [(x, y) for x in s for y in t]

    def kernel(x, y):
        return np.exp(-cdist(x, y, "sqeuclidean") / (2 * L)).mean()

    def row(x, y):
        return [
            np.linalg.norm(x[0] - y[0]),
            jensenshannon(x[1], y[1]),
            wasserstein_distance(x[2], y[2]),
            0,
            np.sqrt(
                max(0, kernel(x[3], x[3]) + kernel(y[3], y[3]) - 2 * kernel(x[3], y[3]))
            ),
        ]

    arr = np.array([row(x, y) for x, y in pairs])
    arr[:, 3] = dtw(*[np.array([z[i][3][:4, -24:] for z in pairs]) for i in (0, 1)])
    return np.median(arr, axis=0)


def rank(groups, cfg, root):
    sources = {
        k: signature(df, 100) for k, df in groups.items() if not k.startswith("_")
    }
    rows = []
    for t in cfg["domains"]:
        for b in cfg["budgets"]:
            target = signature(groups["_" + t], b)
            for s, v in sources.items():
                if len(s) > 1 and b != 10:
                    continue
                for metric, d in zip(methods, distance(v, target)):
                    rows.append(
                        [s, t, b, metric, d, "panel" if len(s) == 1 else "subset"]
                    )
    df = pd.DataFrame(
        rows, columns=["source", "target", "budget", "metric", "distance", "pool"]
    )
    assert np.isfinite(df.distance).all()
    frames = []
    for mode, f in [("all", df), ("outside", df[df.source.str[0] != df.target])]:
        f = f.sort_values(["distance", "source"]).copy()
        f["mode"] = mode
        f["rank"] = f.groupby(["target", "budget", "pool", "metric"]).cumcount() + 1
        frames.append(f)
    blob = pd.concat(frames).to_csv(index=False).encode()
    save(root / "rank.csv", blob)
    save(root / "rank.sha256", sha(blob).encode())

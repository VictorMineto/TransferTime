"""Portable artifacts and paired evaluation in original units."""

import io, zipfile
import numpy as np, pandas as pd
from scipy.signal import welch
from scipy.stats import spearmanr
from ..data import L, H, windows, bounds, norm, csv, save, dump, sha, read
from ..engine import key, load, valid, build, torch
from ..training import tensor


def collect(root, c, g, path, df):
    out = root / "results"
    out.mkdir(exist_ok=True, parents=True)
    budgets = []
    stats = []
    signals = {}
    cost = []
    weights = {}
    curves = []
    tmp = out / "predictions.tmp"
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:

        def put(k, x):
            buf = io.BytesIO()
            np.save(buf, x, allow_pickle=False)
            z.writestr(k + ".npy", buf.getvalue())

        for k in c["domains"]:
            d = g["_" + k]
            w, idx, miss = windows(d, part="test")
            put(k, w[:, :, L:])
            put(k + "dates", d.index.values[idx])
            put(k + "names", np.array(list(d)))
            for b in c["budgets"]:
                lo, a, _ = bounds(len(d), b)
                x = d.values[lo - L : a]
                lag = 7 if k == "X" else 24
                put(k + str(b), np.nanmean(abs(x[lag:] - x[:-lag]), 0))
                _, i, m = windows(d, b)
                budgets.append(
                    [
                        k,
                        b,
                        len(i),
                        m,
                        len(set((i[:, None] + np.arange(-L, H)).ravel())),
                        len(x),
                        str(d.index[lo - L]),
                        str(d.index[a - 1]),
                        len(idx),
                        miss,
                    ]
                )
            for side, f, p in [("S", g[k], 100), ("T", d, 10)]:
                lo, a, _ = bounds(len(f), p)
                w, _, removed = windows(f, p)
                for col in f:
                    x = f[col].values[lo - L : a]
                    y = x[np.isfinite(x)]
                    q1, q3 = np.quantile(y, [0.25, 0.75])
                    iqr = q3 - q1
                    stats.append(
                        [
                            k,
                            side,
                            col,
                            p,
                            len(y),
                            len(x) - len(y),
                            y.mean(),
                            y.std(),
                            y.min(),
                            y.max(),
                            (y == 0).mean(),
                            ((y < q1 - 3 * iqr) | (y > q3 + 3 * iqr)).sum(),
                            removed,
                        ]
                    )
                signals[k + side] = f.iloc[lo - L : a, 0].values
        for row in df.itertuples(index=False):
            if row.kind == "analysis":
                continue
            assert valid(path, row.id)
            obj = load(path / (row.id + ".pt"))
            weights[row.id] = (path / (row.id + ".sha")).read_text()
            if "pred" in obj:
                put(row.id, obj["pred"].numpy())
            history = obj.get("history", [])
            if history:
                for j in range(0, len(history), 10):
                    u = history[j : j + 10]
                    curves.append(
                        [
                            row.id,
                            u[-1][0],
                            np.mean([h[1] for h in u]),
                            u[-1][2],
                            np.mean([h[3] for h in u]),
                        ]
                    )
            cost.append(
                [row.id]
                + [
                    obj.get(k)
                    for k in [
                        "load",
                        "train",
                        "inference",
                        "total",
                        "trainable",
                        "sigma",
                    ]
                ]
            )
    tmp.replace(out / "predictions.npz")
    for method in ["pre", "fine"]:
        id = key(
            "TCN",
            method,
            "E",
            "_" if method == "pre" else "T",
            0 if method == "pre" else 10,
            17,
        )
        model = build("TCN", 17, "zero", load(path / (id + ".pt"))["state"])
        for k, b in [("E", 100), ("_T", 10)]:
            t = tensor(g[k], b).flatten(0, 1)
            signals[method + k] = model.encode(
                t[np.linspace(0, len(t) - 1, 128, dtype=int), :L]
            ).numpy()
    buf = io.BytesIO()
    np.savez(buf, **signals)
    save(out / "signals.npz", buf.getvalue())
    for name, rows, cols in [
        ("cost", cost, "id load train inference total trainable sigma"),
        ("learning", curves, "id step loss validation mmd"),
        (
            "budgets",
            budgets,
            "target budget windows excluded unique_points elapsed_steps start end test_origins test_excluded",
        ),
        (
            "statistics",
            stats,
            "domain side channel budget observed missing mean std min max zero_fraction extreme_count dropped_windows",
        ),
    ]:
        csv(out / (name + ".csv"), pd.DataFrame(rows, columns=cols.split()))
    dump(root / "runs/weights.json", weights)


def gain(e, base):
    return 100 * (1 - np.asarray(e) / np.where(np.asarray(base) > 1e-8, base, np.nan))


def regret(e, candidates):
    return e - min(candidates)


def samples(n):
    rng = np.random.default_rng(2026)
    indices = (rng.integers(n, size=(500, (n + 6) // 7, 1)) + np.arange(7)) % n
    return np.array(
        [np.bincount(x[:n], minlength=n) / n for x in indices.reshape(500, -1)]
    )


groups = ["net", "method", "source", "target", "budget"]


def measure(root, c):
    out = root / "results"
    df = pd.read_csv(root / "runs/plan.csv")
    rows = []
    horizons = []
    boots = {}
    raw = {}
    with np.load(out / "predictions.npz") as z:
        for t in c["domains"]:
            y = z[t].astype(float)
            names = z[t + "names"]
            weights = samples(y.shape[1])
            bases = {}
            sims = {}
            for r in (
                df[df.target == t]
                .sort_values("method", key=lambda m: m.ne("scratch"))
                .itertuples(index=False)
            ):
                pred = z[r.id]
                err = abs(pred - y)
                mae = err.mean((1, 2))
                rmse = np.sqrt(np.mean(err**2, (1, 2)))
                if not np.isfinite(err).all() or err.shape != y.shape:
                    raise ValueError(r.id)
                horizons.extend([[r.id, k, *v] for k, v in zip(names, err.mean(1))])
                draws = err.mean(2) @ weights.T
                for b in [r.budget] if r.budget else c["budgets"]:
                    code = (r.net, b, r.seed)
                    if r.method == "scratch":
                        bases[code] = mae, draws
                    scale = z[t + str(b)]
                    if r.method != "base":
                        base, bd = bases[code]
                        gs = gain(mae, base)
                        delta = base - mae
                        boots.setdefault((r.net, r.method, r.source, t, b), []).append(
                            np.nanmean(gain(draws, bd), 0)
                        )
                    else:
                        gs = delta = np.full(len(names), np.nan)
                    for j, k in enumerate(names):
                        rows.append(
                            [
                                r.id,
                                r.net,
                                r.method,
                                r.source,
                                t,
                                b,
                                r.seed,
                                k,
                                mae[j],
                                rmse[j],
                                mae[j] / scale[j] if scale[j] > 1e-8 else np.nan,
                                delta[j],
                                gs[j],
                            ]
                        )
    a = pd.DataFrame(
        rows,
        columns=[
            "id",
            *groups,
            "seed",
            "channel",
            "mae",
            "rmse",
            "mase",
            "delta",
            "gain",
        ],
    )
    csv(out / "series.csv", a)
    csv(
        out / "horizons.csv",
        pd.DataFrame(horizons, columns=["id", "channel"] + list(range(1, 25))),
    )
    transfer = a[a.method != "base"].copy()
    transfer["negative"] = (
        (transfer.gain < 0).where(transfer.gain.notna()).astype(float)
    )
    series = (
        transfer.groupby(groups + ["channel"])
        .agg(
            gain=("gain", "mean"),
            negative=("negative", "mean"),
            seed_sd=("gain", "std"),
        )
        .reset_index()
    )
    csv(out / "by_channel.csv", series)
    table = series.groupby(groups).agg(
        gain=("gain", "mean"), median=("gain", "median"), negative=("negative", "mean")
    )
    table["seed_sd"] = (
        transfer.groupby(groups + ["seed"])
        .gain.mean()
        .groupby(level=list(range(5)))
        .std()
    )
    table[["low", "high"]] = [
        np.nanpercentile(np.mean(boots[k], 0), [2.5, 97.5]) for k in table.index
    ]
    table = table.reset_index()
    csv(out / "transfer.csv", table)
    by = a.groupby(groups + ["channel"]).mae.mean().reset_index()
    ref = by[(by.method == "scratch") & (by.budget == 100)][
        ["net", "target", "channel", "mae"]
    ].rename(columns={"mae": "threshold"})
    h = by.merge(ref)
    h["hit"] = h.budget.where(h.mae <= h.threshold)
    hit = (
        h.groupby(["net", "method", "source", "target", "channel"])
        .hit.min()
        .fillna("not reached")
        .reset_index()
    )
    csv(out / "thresholds.csv", hit)
    # Compare even deterministic baselines to the seed-averaged TCN scratch, within channel.
    ref = by[(by.method == "scratch") & (by.net == "TCN")][
        ["target", "budget", "channel", "mae"]
    ].rename(columns={"mae": "ref"})
    rel = by.merge(ref)
    rel["vs_TCN"] = gain(rel.mae, rel.ref)
    csv(out / "relative.csv", rel.groupby(groups).vs_TCN.mean().reset_index())
    return table


def selection(root, table):
    ranks = pd.read_csv(root / "runs/rank.csv")
    rows = []
    for (n, m, t, b), v in table[
        table.budget.isin([10, 100])
        & table.method.isin(["fine", "mmd", "frozen", "zero"])
    ].groupby(["net", "method", "target", "budget"]):
        e = {k: 1 - g / 100 for k, g in zip(v.source, v.gain)}
        for (pool, mode, metric), block in ranks[
            (ranks.target == t) & (ranks.budget == b)
        ].groupby(["pool", "mode", "metric"]):
            if not set(block.source) <= set(e):
                continue
            x = block.sort_values("rank")
            s = x.source.iloc[0]
            errors = np.array([e[k] for k in x.source])
            rho = (
                spearmanr(x.distance, -errors).statistic
                if x.distance.nunique() > 1 and np.ptp(errors) > 0
                else np.nan
            )
            rows.append(
                [
                    n,
                    m,
                    t,
                    b,
                    pool,
                    mode,
                    metric,
                    s,
                    e[s],
                    regret(e[s], errors),
                    float(regret(e[s], errors) <= 1e-9),
                    int(e[s] > 1),
                    rho,
                    errors.mean(),
                    errors.min(),
                    e[t],
                    1.0,
                    np.mean(errors > 1),
                ]
            )
    a = pd.DataFrame(
        rows,
        columns="net method target budget pool mode metric choice error regret hit harmful spearman uniform oracle intra scratch uniform_harmful".split(),
    )
    csv(root / "results/selection.csv", a)
    return a

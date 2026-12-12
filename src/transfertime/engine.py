"""Plan, workers and integrity-checked task checkpoints."""

import io, os, multiprocessing as mp
from pathlib import Path
from time import perf_counter as clock
from functools import lru_cache
import numpy as np, pandas as pd, torch
from .data import read, save, sha, norm, windows, L, H
from .training import build, train, predict, tensor


def groups(d, i, c):
    g = {}
    for k, x in d.items():
        g[k] = x[i[k]["S"]]
        g["_" + k] = x[i[k]["T"]]
        if c["subsets"] and g[k].shape[1] >= 16:
            for j in range(4):
                g[k + str(j)] = g[k].iloc[:, 4 * j : 4 * j + 4]
    return g


def key(net, m, s, t, b, r):
    return f"{net}-{m}-{s}-{t}-{b}-{r}"


def plan(c, g):
    rows = {}
    D = c["domains"]

    def add(net, m, s, t, b, r):
        id = key(net, m, s, t, b, r)
        dep = ""
        if m in ["zero", "fine", "frozen", "mmd", "control"]:
            dep = key(net, "pre", s, "_", 0, r)
        kind = dict(
            pre="pretraining",
            zero="inference",
            base="baseline",
            scratch="training",
            long="training",
        ).get(m, "adaptation")
        rows[id] = [id, kind, net, m, s, t, b, r, dep]

    for t in D:
        for b in c["budgets"]:
            for n in ["Persistence", "Seasonal", "Ridge"]:
                add(n, "base", "_", t, b if n == "Ridge" else 0, 0)
            for r in c["seeds"]:
                add("DLinear", "base", "_", t, b, r)
                for n in c["nets"]:
                    add(n, "scratch", "_", t, b, r)
                    if n == "TCN" and b == 10:
                        add(n, "long", "_", t, b, r)
                    for s in g:
                        if s.startswith("_"):
                            continue
                        if len(s) > 1:
                            if n != "TCN" or b != 10:
                                continue
                            modes = ["fine"]
                        else:
                            if b not in (10, 100) and s not in (t, D[D.index(t) - 1]):
                                continue
                            modes = ["zero", "frozen", "fine", "mmd"]
                            if n == "TCN" and b == 10 and s == t:
                                modes += ["control"]
                        add(n, "pre", s, "_", 0, r)
                        for m in modes:
                            add(n, m, s, t, 0 if m == "zero" else b, r)
    for a in "ABC":
        rows[a] = [a, "analysis", "_", a, "_", "_", 0, 0, "all predictions"]
    return pd.DataFrame(
        rows.values(),
        columns="id kind net method source target budget seed dependency".split(),
    ).sort_values("id")


def init(g, c, path):
    global G, C, P
    G, C, P = g, c, path
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cached.cache_clear()
    testset.cache_clear()


@lru_cache(60)
def cached(k, b, part="train"):
    return tensor(G[k], b, part)


@lru_cache(4)
def testset(k):
    return norm(windows(G["_" + k], part="test")[0])


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def valid(path, id):
    f = path / (id + ".pt")
    h = f.with_suffix(".sha")
    return f.exists() and h.exists() and h.read_text() == sha(f.read_bytes())


def work(row):
    id, kind, n, m, s, t, b, r, dep = row
    out = {}
    start = clock()
    state = load(P / (dep + ".pt"))["state"] if dep else None
    target = "_" + t
    neural = n not in ["Persistence", "Seasonal", "Ridge"]
    if neural:
        model = build(n, r, m, state)
        out.update(
            total=sum(z.numel() for z in model.parameters()),
            trainable=sum(z.numel() for z in model.parameters() if z.requires_grad),
        )
    if m != "pre":
        z, mu, sd = testset(t)
        x = torch.from_numpy(z[:, :, :L]).flatten(0, 1)
    val = None
    src = None
    if m == "pre":
        w = cached(s, 100)
        val = cached(s, 100, "val")
    elif b:
        w = cached(target, b)
        if m in ["control", "mmd"]:
            src = cached(s, 100)
        if m == "long":
            cut = int(w.size(1) * 0.8)
            val = w[:, cut:]
            w = w[:, : max(1, cut - H + 1)]
    out["load"] = clock() - start
    start = clock()
    if neural:
        if m != "zero":
            steps = C["pre"] if m == "pre" else C["long"] if m == "long" else C["steps"]
            out["history"], out["sigma"] = train(
                model, w, m, steps, r, C["batch"], src, val
            )
        model.eval()
        out["state"] = model.state_dict()
        if m == "pre" or (n == "TCN" and m == "fine" and b == 10 and r == 17):
            with torch.no_grad():
                out["features"] = {
                    k: model.encode(
                        cached(k, p).flatten(0, 1)[
                            :: max(1, cached(k, p).size(0) * cached(k, p).size(1) // 96)
                        ][:96, :L]
                    )
                    for k, p in [(s, 100)] + ([] if t == "_" else [(target, 10)])
                }

        def forecast(x):
            return predict(model, x)

    elif n == "Ridge":
        a = w.flatten(0, 1).double()
        u = a[:, :L]
        coef = torch.linalg.solve(
            u.T @ u + torch.eye(L, dtype=u.dtype), u.T @ a[:, L:]
        ).float()
        out["coef"] = coef

        def forecast(x):
            return x @ coef

    else:
        lag = 1 if n == "Persistence" else (7 if t == "X" else 24)

        def forecast(x):
            return x[:, -lag:].repeat(1, H // lag + 1)[:, :H]

    out["train"] = clock() - start
    if m != "pre":
        forecast(x[:128])
        start = clock()
        pred = forecast(x)
        out["inference"] = clock() - start
        arr = pred.numpy().reshape(*mu.shape[:2], H) * sd + mu
        assert np.isfinite(arr).all()
        out["pred"] = torch.tensor(arr, dtype=torch.float32)
        out["mae"] = torch.tensor(
            abs(out["pred"].numpy() - (z[:, :, L:] * sd + mu)).mean((1, 2))
        )
    f = P / (id + ".pt")
    buf = io.BytesIO()
    torch.save(out, buf)
    save(f, buf.getvalue())
    save(f.with_suffix(".sha"), sha(buf.getvalue()).encode())
    return id


def execute(df, g, c, path, jobs, log):
    path.mkdir(exist_ok=True, parents=True)
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    with ctx.Pool(jobs, init, (g, c, path)) as pool:
        for pre in (True, False):
            tasks = [
                row
                for row in df.itertuples(index=False, name=None)
                if row[1] != "analysis"
                and (row[3] == "pre") == pre
                and not valid(path, row[0])
            ]
            with log.open("a") as f:
                for j, id in enumerate(pool.imap_unordered(work, tasks)):
                    print(pd.Timestamp.now(tz="UTC"), id, file=f, flush=True)
                    if j % 50 == 0:
                        print(j + 1, len(tasks), id, flush=True)

"""Exploratory extension only. Do not mix with the locked 1,500-step arm."""

from pathlib import Path
import numpy as np, pandas as pd, torch, io
from transfertime.training import train, build, predict, tensor, clock
from transfertime.data import H, L, prepare, norm, windows, save, csv
from transfertime.evaluation import gain
from transfertime.engine import key

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
d, info = prepare("ET")
out = Path("results")
from transfertime.archive import restore
restore()
rows = []
curves = []
arrays = {}
with np.load(out / "predictions.npz") as z:
    for t, df in d.items():
        g = df[info[t]["T"]]
        w = tensor(g, 10)
        cut = int(w.size(1) * 0.8)
        test, mu, sd = norm(windows(g, part="test")[0])
        x = torch.from_numpy(test[:, :, :L]).flatten(0, 1)
        for seed in [17, 42, 93]:
            start = clock()
            net = build("TCN", seed, "long")
            h, _ = train(
                net, w[:, : cut - H + 1], "long", 6000, seed, 16, val=w[:, cut:]
            )
            curve = [(i, v) for i, _, v, _ in h if v is not None]
            curves.extend([[t, seed, i, v] for i, v in curve])
            best = min(curve, key=lambda item: item[1])[0]
            pred = predict(net, x).numpy().reshape(test[:, :, L:].shape) * sd + mu
            arrays[t + str(seed)] = pred

            def err(p):
                return abs(p.astype(float) - z[t]).mean((1, 2))

            short = err(z[key("TCN", "scratch", "_", t, 10, seed)])
            ft = err(z[key("TCN", "fine", t, t, 10, seed)])
            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            save(Path("runs/weights/plateau") / (t + str(seed) + ".pt"), buf.getvalue())
            rows.append(
                [
                    t,
                    seed,
                    best,
                    6000 - best,
                    clock() - start,
                    gain(err(pred), short).mean(),
                    gain(ft, err(pred)).mean(),
                ]
            )
            csv(
                out / "plateau.csv",
                pd.DataFrame(
                    rows,
                    columns="target seed selected remaining seconds long_vs_short fine_vs_long".split(),
                ),
            )
            csv(
                out / "plateau_validation.csv",
                pd.DataFrame(curves, columns="target seed step validation".split()),
            )
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            save(out / "plateau.npz", buf.getvalue())

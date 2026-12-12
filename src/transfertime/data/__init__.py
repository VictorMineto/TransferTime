"""Pinned inputs, channel eligibility and rolling origin design."""

import hashlib, json, os, urllib.request, shutil
from pathlib import Path
import numpy as np
import pandas as pd

L, H = 96, 24
names = dict(E="electricity", T="traffic", W="weather", X="exchange_rate")
origins = dict(
    E="UCI ElectricityLoadDiagrams, benchmark load units",
    T="California PeMS, occupancy fraction",
    W="Jena weather station, units in headers",
    X="Lai et al. exchange panel, rate units",
)
rev = "2b66e59ee19dac8f6f19fb5d4997f289fdfea357"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, b):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_bytes(b)
    tmp.replace(p)


def dump(p, obj):
    save(p, json.dumps(obj, indent=2, allow_nan=False).encode())


def read(p):
    return json.loads(Path(p).read_text())


def csv(p, df):
    save(p, df.to_csv(index=False).encode())


def get(k, folder=None):
    name = names[k]
    size, digest, n, c = read("configs/checksums.json")[name]
    url = f"https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{rev}/{name}/{name}.csv"
    p = Path(folder or "data/raw") / (name + ".csv")
    if folder and not p.exists():
        p = p.parent / name / p.name
    if not folder and not p.exists():
        with urllib.request.urlopen(url, timeout=180) as r:
            b = r.read()
        if sha(b) != digest:
            raise ValueError("Download rejected")
        save(p, b)
    if p.stat().st_size != size or sha(p.read_bytes()) != digest:
        raise ValueError(f"Corrupt input {p}")
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    assert df.shape == (n, c) and df.index.name == "date"
    info = dict(
        url=url,
        revision=rev,
        sha256=digest,
        bytes=size,
        rows=n,
        columns=list(df),
        origin=origins[k],
        attribution="THUML Time-Series-Library, CC BY 4.0 dataset card. Original rights may differ. No raw redistribution.",
        duplicates=int(df.index.duplicated().sum()),
        steps=df.index.to_series().diff().astype(str).value_counts().to_dict(),
        sentinels=int((df == -9999).sum().sum()),
        missing=int(df.isna().sum().sum()),
    )
    if k == "W":
        df = df[~df.index.duplicated()].replace(-9999, np.nan)
        # Exclude maxima, angular and accumulated variables, unknown OT and close physical transforms.
        keep = [
            "p (mbar)",
            "T (degC)",
            "rh (%)",
            "wv (m/s)",
            "SWDR (W/m�)",
            "Tlog (degC)",
            "rho (g/m**3)",
            "Tdew (degC)",
        ]
        g = df[keep].resample("h", closed="right", label="right")
        df = g.mean().where(g.count() == 6)
    info.update(
        process=(
            "Complete right-ended hourly means of six samples, first duplicate retained, -9999 missing, whitelist in data module"
            if k == "W"
            else "Original values and grid"
        ),
        frequency="step" if k == "X" else "hour",
    )
    return df, info


def synthetic(k):
    t = np.arange(1800)
    rng = np.random.default_rng(ord(k))
    x = rng.normal(size=(len(t), 8))
    for j in range(1, len(x)):
        x[j] += 0.6 * x[j - 1]
    return pd.DataFrame(
        x + np.sin(t[:, None] * 2 * np.pi / 24),
        index=pd.date_range("2000", periods=len(t), freq="h"),
        columns=list("abcdefgh"),
    ), dict(synthetic=True)


def split(df):
    a = int(0.7 * len(df))
    seen = set()
    valid = []
    for col in sorted(df, key=lambda c: sha(("17:" + c).encode())):
        x = df[col].values[:a]
        h = sha(x.tobytes())
        if h not in seen and np.isfinite(x).mean() > 0.95 and np.nanstd(x) > 1e-8:
            valid.append(col)
            seen.add(h)
    m = min(16, len(valid) // 2 if len(valid) < 24 else 16)
    if m < 2:
        raise ValueError("Too few eligible channels")
    return valid[:m], valid[m : m + min(8, m)]


def grid(d, freq):
    if not d.equals(pd.date_range(d[0], periods=len(d), freq=freq)):
        raise ValueError("Irregular grid")


def prepare(domains, smoke=False, folder=None):
    panels = {}
    meta = {}
    seen = set()
    for k in domains:
        df, i = synthetic(k) if smoke else get(k, folder)
        grid(df.index, "D" if k == "X" and not smoke else "h")
        s, t = split(df)
        a, b = int(0.7 * len(df)), int(0.8 * len(df))
        i.update(
            S=s,
            T=t,
            excluded=[x for x in i.get("columns", df) if x not in s + t],
            bounds=[str(df.index[j]) for j in [0, a, b, -1]],
        )
        for c in s + t:
            h = sha(df[c].values[:a].tobytes())
            assert h not in seen
            seen.add(h)
        panels[k] = df[s + t]
        meta[k] = i
    return panels, meta


def bounds(n, p):
    a = int(0.7 * n)
    b = int(0.8 * n)
    return a - max(1, int((a - L - H + 1) * p / 100)) - H + 1, a, b


def windows(df, p=100, part="train"):
    start, a, b = bounds(len(df), p)
    lo, hi, stride = {
        "train": (start, a, 1),
        "val": (a, b, H),
        "test": (b, len(df), H),
    }[part]
    if hi - lo < H or lo < L:
        raise ValueError("Too short")
    w = np.lib.stride_tricks.sliding_window_view(df.values.T, L + H, axis=1)[
        :, lo - L : hi - L - H + 1 : stride
    ]
    mask = np.isfinite(w).all((0, 2))
    if not mask.any():
        raise ValueError("No valid windows")
    return (
        w[:, mask].astype("f"),
        np.arange(lo, hi - H + 1, stride)[mask],
        int((~mask).sum()),
    )


def norm(w):
    x = w[..., :L]
    mu = x.mean(-1, keepdims=True, dtype=float)
    sd = x.std(-1, keepdims=True, dtype=float)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((w - mu) / sd).astype("f"), mu, sd

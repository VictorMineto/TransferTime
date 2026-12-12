import numpy as np, pandas as pd, pytest, torch
from transfertime.data import *
from transfertime.engine import plan, groups, init, work, load, valid, execute
from transfertime.training import build, train, tensor, predict
from transfertime.models import models, mmd
from transfertime.evaluation import gain, regret, samples
from transfertime.distances import signature, distance, rank
from transfertime.cli import fingerprint

torch.set_num_threads(1)


def inputs():
    d, i = prepare("ET", True)
    c = read("configs/smoke.yaml")
    return groups(d, i, c), c


def test_split():
    d, _ = synthetic("E")
    d["copy"] = d.a
    s, t = split(d)
    assert not set(s) & set(t) and len(set(s + t) & {"a", "copy"}) == 1
    grid(d.index, "h")
    with pytest.raises(ValueError):
        grid(d.index.delete(4), "h")
    with pytest.raises(ValueError):
        split(d * np.nan)
    a = int(0.7 * len(d))
    b = int(0.8 * len(d))
    past = set()
    for p in (1, 5, 10, 25, 50, 100):
        w, i, _ = windows(d, p)
        assert past <= set(i) and i[-1] + 24 == a
        past = set(i)
    _, v, _ = windows(d, part="val")
    _, test, _ = windows(d, part="test")
    assert a == v[0] and v[-1] + 24 <= b == test[0] and np.all(np.diff(test) == 24)


def test_masks():
    d, _ = synthetic("E")
    with pytest.raises(ValueError):
        windows(d.iloc[:70])
    with pytest.raises(ValueError):
        windows(d * np.nan)
    d.iloc[500, 0] = np.nan
    w, _, n = windows(d)
    assert n == 120
    for v in [w, w * 0 + 2]:
        z, m, s = norm(v)
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z * s + m, v, atol=1e-6)


def test_future(tmp_path):
    g, c = inputs()
    states = []
    ranks = []
    for j in range(2):
        for d in g.values():
            if j:
                d.iloc[int(0.8 * len(d)) + 1 :] += 5
        w = tensor(g["E"])
        val = tensor(g["E"], part="val")
        m = build("TCN", 17, "pre")
        train(m, w, "pre", 4, 17, 8, val=val)
        states.append(m.state_dict())
        rank(g, c, tmp_path)
        ranks.append((tmp_path / "rank.sha256").read_text())
        z = norm(windows(g["_T"], part="test")[0])[0][:, 0, :L]
        if j:
            np.testing.assert_array_equal(z, x)
        x = z.copy()
    assert ranks[0] == ranks[1] and all(
        torch.equal(states[0][k], v) for k, v in states[1].items()
    )


@pytest.mark.parametrize("net", models)
def test_network(net):
    m = build(net, 17, "scratch")
    x = torch.randn(8, L)
    y = m(x)
    assert y.shape == (8, H)
    y.abs().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    if net == "TCN":
        assert m.receptive >= L
        z = m.sequence(x, True)
        torch.testing.assert_close(m.encode(x), z[:, -1])
        x[:, 50:] += 10
        torch.testing.assert_close(m.sequence(x, True)[:, :50], z[:, :50])
    if net == "NBEATS":
        torch.testing.assert_close(m.components(x).sum(0), y)


@pytest.mark.parametrize("net", ["TCN", "NBEATS", "LSTM"])
def test_frozen(net):
    w = tensor(inputs()[0]["E"])
    m = build(net, 42, "pre")
    state = m.state_dict()
    z = build(net, 17, "zero", state)
    f = build(net, 17, "frozen", state)
    u = build(net, 17, "fine", state)
    predict(z, w[0, :20, :L])
    train(f, w, "frozen", 2, 17, 8)
    train(u, w, "fine", 2, 17, 8)
    assert all(torch.equal(v, state[k]) for k, v in z.state_dict().items())
    assert all(
        torch.equal(v, state[k]) for k, v in f.named_parameters() if not v.requires_grad
    )
    assert any(not torch.equal(v, state[k]) for k, v in u.named_parameters())
    assert not {p.data_ptr() for p in f.parameters()} & {
        p.data_ptr() for p in u.parameters()
    }


def test_metrics():
    x = torch.randn(8, 10, requires_grad=True)
    y = torch.randn(7, 10)
    assert abs(mmd(x, x, 1).item()) < 1e-6
    a = mmd(x, y, 2)
    a.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    torch.testing.assert_close(a, mmd(y, x, 2))
    assert (
        gain(3, 4) == 25
        and gain(5, 4) == -25
        and np.isnan(gain(1, 0))
        and regret(3, [3, 1]) == 2
    )
    assert np.allclose(samples(11).sum(1), 1)
    g, _ = inputs()
    a, b = [signature(g[k], 10) for k in "ET"]
    np.testing.assert_allclose(distance(a, b), distance(b, a), atol=1e-7)


def test_restart(tmp_path):
    g, c = inputs()
    df = plan(c, g)
    assert df.id.is_unique
    assert fingerprint(c) != fingerprint(dict(c, steps=1))
    df = df[df.method == "scratch"].iloc[:2]
    log = tmp_path / "log"
    execute(df.iloc[:1], g, c, tmp_path, 1, log)
    execute(df, g, c, tmp_path, 1, log)
    assert len(log.read_text().splitlines()) == 2
    id = df.id.iloc[0]
    file = tmp_path / (id + ".pt")
    a = load(file)["pred"]
    file.write_bytes(b"bad")
    assert not valid(tmp_path, id)
    execute(df, g, c, tmp_path, 1, log)
    torch.testing.assert_close(a, load(file)["pred"], atol=1e-6, rtol=1e-6)


def test_real_if_present():
    root = Path("profiles/quick")
    if not (root / "results/series.csv").exists():
        pytest.skip("Run quick first")
    with np.load(root / "results/predictions.npz") as z:
        a = pd.read_csv(root / "results/series.csv")
        assert "synthetic" not in read(root / "data/manifest.json")["E"]
        for id, g in a.groupby("id"):
            t = g.target.iloc[0]
            np.testing.assert_allclose(
                abs(z[id].astype(float) - z[t]).mean((1, 2)),
                g.mae.values[: len(z[t])],
                rtol=1e-6,
            )


def test_reject_incomplete_or_synthetic(tmp_path):
    import shutil
    from transfertime.reporting import integrity

    src = Path("profiles/quick")
    if not (src / "results/cost.csv").exists():
        pytest.skip("Run quick first")
    cfg = read("configs/quick.yaml")
    for folder in ["runs", "results", "data"]:
        (tmp_path / folder).mkdir()
        for f in (src / folder).glob("*"):
            if f.is_file():
                shutil.copy(f, tmp_path / folder)
    integrity(tmp_path, cfg)
    path = tmp_path / "data/manifest.json"
    manifest = read(path)
    manifest["E"]["synthetic"] = True
    dump(path, manifest)
    with pytest.raises(ValueError, match="input mismatch"):
        integrity(tmp_path, cfg)
    shutil.copy(src / "data/manifest.json", path)
    path = tmp_path / "runs/plan.csv"
    csv(path, pd.read_csv(path).iloc[1:])
    with pytest.raises(ValueError, match="invalid plan"):
        integrity(tmp_path, cfg)


def test_published_results():
    from transfertime.reporting import headline, payload

    root = Path(".")
    if not Path("results/transfer.csv").is_file():
        pytest.skip("Run full first")
    cfg = read("configs/full.yaml")

    def table(name):
        return pd.read_csv("results/" + name + ".csv", float_precision="round_trip")

    a, s = table("transfer"), table("selection")
    assert Path("README.md").read_text(encoding="utf8").startswith(headline(cfg, a, s))
    assert payload(root, cfg, a) in Path("demo/index.html").read_text(encoding="utf8")
    with np.load("results/predictions.npz") as z:
        for t in cfg["domains"]:
            for seed in cfg["seeds"]:
                f = z[f"TCN-fine-{t}-{t}-10-{seed}"]
                b = z[f"TCN-control-{t}-{t}-10-{seed}"]
                np.testing.assert_allclose(f, b, atol=1e-6, rtol=1e-6)
                assert f.shape == z[t].shape

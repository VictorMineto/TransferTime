"""Rebuild from portable observations, then audit plan and file integrity."""

import platform, re, sys, importlib.metadata as pkg
from pathlib import Path
from .text import write, headline
from .plots import *
from .demo import demo, payload
from ..data import names
from ..engine import plan


def check(ok, why):
    if not ok:
        raise ValueError(why)


def integrity(root, c):
    runs = root / "runs"
    meta = read(root / "data/manifest.json")
    checks = read("configs/checksums.json")
    g = {}
    check(set(meta) == set(c["domains"]), "domain mismatch")
    for t, v in meta.items():
        g[t] = None
        if c["profile"] != "smoke":
            check(
                v.get("sha256") == checks[names[t]][1] and not v.get("synthetic"),
                "input mismatch",
            )
        check(not set(v["S"]) & set(v["T"]), "overlap")
        if c["subsets"] and len(v["S"]) >= 16:
            for j in range(4):
                g[t + str(j)] = None
    q = plan(c, g)
    actual = pd.read_csv(runs / "plan.csv", keep_default_na=False)
    check(
        q.to_csv(index=False) == actual.to_csv(index=False) and actual.id.is_unique,
        "invalid plan",
    )
    tasks = set(q[q.kind != "analysis"].id)
    check(
        tasks
        == set(read(runs / "weights.json"))
        == set(pd.read_csv(root / "results/cost.csv").id),
        "task missing",
    )
    h = sha((runs / "rank.csv").read_bytes())
    check(
        h == (runs / "rank.sha256").read_text() == read(runs / "blind.json")["sha256"],
        "rank lock",
    )
    check(
        read(runs / "blind.json")["digest"] == read(runs / "freeze.json")["digest"],
        "invalid rank config",
    )
    with np.load(root / "results/predictions.npz") as z:
        check(
            set(q[~q.kind.isin(["pretraining", "analysis"])].id)
            == {k for k in z.files if "-" in k},
            "missing or extra predictions",
        )
        for t, v in meta.items():
            check(
                list(z[t + "names"]) == v["T"] and len(z[t + "dates"]) == z[t].shape[1],
                "channel alignment",
            )
            check(
                (np.diff(z[t + "dates"]) > np.timedelta64(0, "s")).all(), "date order"
            )
    return q


def report(root, c):
    q = integrity(root, c)
    table = measure(root, c)
    sel = selection(root, table)
    figures(root, c, table, sel)
    demo(root, c, table)
    write(root, c, table, sel)
    r = root / "runs"
    out = root / "results"
    files = [
        *out.glob("*.csv"),
        *out.glob("*.npz"),
        *sorted((root / "figures").glob("*")),
        root / "demo/index.html",
        root / "README.md",
        root / "data/manifest.json",
        r / "plan.csv",
        r / "rank.csv",
        r / "weights.json",
        r / "freeze.json",
        r / "blind.json",
    ]
    if c["profile"] == "full":
        files.append(root / "docs/results.md")
    dump(
        r / "artifacts.json",
        {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in files},
    )
    completion(root, c, q, "reported")


def completion(root, c, q, status):
    n = len(q)
    p = c["profile"]
    steps = {
        k: dict(
            status="measured",
            count=int(len(v)),
            proof="runs/weights.json and results/cost.csv",
        )
        for k, v in q.groupby("kind")
        if k != "analysis"
    }
    for a, proof in zip("ABC", ["thresholds", "transfer", "selection"]):
        steps[a] = dict(status="measured", count=1, proof="results/" + proof + ".csv")
    for name, file in [
        ("datasets", "data/manifest.json"),
        ("protocol", "runs/freeze.json"),
        ("blind_selection", "runs/blind.json"),
        ("report", "runs/artifacts.json"),
        ("tests", "runs/pytest.txt"),
        ("browser", "runs/browser.json"),
        ("notebooks", "runs/notebooks.json"),
        ("replication", "runs/replication.json"),
        ("literature", "docs/literature.md"),
        ("interview", "docs/interview_fr.md"),
        ("inspection", "runs/inspection.md"),
        ("packaging", "runs/archive-check.json"),
    ]:
        if (root / file).exists():
            steps[name] = dict(status="recorded", proof=file)
    if (root / "results/plateau.csv").exists():
        steps["exploratory_extension"] = dict(
            status="measured",
            count=6,
            proof="results/plateau.csv",
            included_in_plan=False,
        )
    commands = [
        "python -m pip install -r requirements-lock.txt",
        "python -m pip install -e . --no-deps",
        "python -m pytest -q",
    ] + [
        "python -m transfertime.cli "
        + a
        + " --profile "
        + p
        + (" --resume" if a == "run" else "")
        for a in ("plan", "run", "report", "verify")
    ]
    if p == "full":
        commands += [
            "python -m transfertime.pilot",
            "python scripts/notebooks.py",
            "python scripts/check_browser.py",
            "python scripts/plateau.py",
        ]
    dump(
        root / "results/completion.json",
        dict(
            profile=p,
            status=status,
            planned=n,
            succeeded=n,
            invalid=0,
            missing=0,
            commands=commands,
            steps=steps,
            environment=dict(
                python=sys.version,
                system=platform.platform(),
                cpu=platform.processor() or platform.machine(),
                device="CPU",
                batch=c["batch"],
                packages={
                    k: pkg.version(k)
                    for k in [
                        "numpy",
                        "scipy",
                        "pandas",
                        "torch",
                        "scikit-learn",
                        "matplotlib",
                        "pytest",
                        "nbclient",
                    ]
                },
            ),
        ),
    )


def verify(root, c):
    q = integrity(root, c)
    r = root / "runs"
    out = root / "results"
    hashes = read(r / "artifacts.json")
    for f, d in hashes.items():
        check(sha((root / f).read_bytes()) == d, "changed " + f)
    check(len(list((root / "figures").glob("0*"))) == 9, "missing figure")
    a = pd.read_csv(out / "transfer.csv", float_precision="round_trip")
    s = pd.read_csv(out / "selection.csv", float_precision="round_trip")
    text = (root / "README.md").read_text(encoding="utf8")
    check(text.startswith(headline(c, a, s)), "README mismatch")
    for f in re.findall(r"\]\(([^)]+)\)", text):
        check((root / f).exists(), "missing " + f)
    check(
        payload(root, c, a) in (root / "demo/index.html").read_text(encoding="utf8"),
        "demo mismatch",
    )
    series = pd.read_csv(out / "series.csv")
    actual = series.groupby("id", sort=False)
    with np.load(out / "predictions.npz") as z:
        for row in q[~q.kind.isin(["analysis", "pretraining"])].itertuples():
            v = actual.get_group(row.id)
            y = z[row.target].astype(float)
            err = abs(z[row.id] - y)
            np.testing.assert_allclose(
                np.tile(err.mean((1, 2)), len(v) // len(y)),
                v.mae,
                rtol=1e-7,
                atol=1e-10,
            )
    for col in ["gain", "low", "high"]:
        check(np.isfinite(a[col]).all(), "undefined score")
    summary = (
        series[series.method != "base"]
        .groupby(groups + ["channel"])
        .gain.mean()
        .groupby(level=list(range(5)))
        .mean()
    )
    np.testing.assert_allclose(
        summary.values, a.set_index(groups).sort_index().gain, atol=1e-8
    )
    check(
        set(s.metric) == {"acf", "spectral", "wasserstein", "dtw", "kernel"},
        "selection incomplete",
    )
    if c["profile"] == "full":
        for filename in [
            "protocol",
            "interview_fr",
            "results",
            "reproduction",
            "decisions",
            "literature",
        ]:
            check((root / "docs" / (filename + ".md")).stat().st_size > 500, filename)
        check(len(list((root / "notebooks").glob("*.ipynb"))) == 7, "notebook count")
        for book in (root / "notebooks").glob("*.ipynb"):
            cells = [x for x in read(book)["cells"] if x["cell_type"] == "code"]
            check(
                cells
                and all(
                    x["execution_count"]
                    and not any(y["output_type"] == "error" for y in x["outputs"])
                    for x in cells
                ),
                str(book),
            )
        if (out / "plateau.csv").exists():
            with np.load(out / "predictions.npz") as z, np.load(
                out / "plateau.npz"
            ) as extra:
                for row in pd.read_csv(out / "plateau.csv").itertuples():
                    t = row.target

                    def mae(v):
                        return abs(v.astype(float) - z[t]).mean((1, 2))

                    ref = mae(extra[t + str(row.seed)])
                    fine = mae(z[key("TCN", "fine", t, t, 10, row.seed)])
                    np.testing.assert_allclose(gain(fine, ref).mean(), row.fine_vs_long)
    completion(root, c, q, "verified")
    print(f"{c['profile']} verified: {len(q)} tasks, {len(series)} score rows")

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
import argparse, sys
from .data import *
from .engine import groups, plan, execute, clock
from .distances import rank


def fingerprint(c):
    base = Path(__file__).parent
    files = [
        Path("docs/protocol.md"),
        Path("configs/checksums.json"),
        base / "engine.py",
    ] + [base / k / "__init__.py" for k in ["data", "models", "training", "distances"]]
    # The original byte-level lock predates pretty-printing. Accept formatting only
    # when every training module has the same Python syntax tree as its snapshot.
    import ast, gzip

    original = json.loads(
        gzip.decompress(Path("configs/preformat.json.gz").read_bytes())
    )
    live = [p.read_text(encoding="utf8") for p in files[2:]]

    def tree(text):
        return ast.dump(ast.parse(text))

    sources = original if list(map(tree, original)) == list(map(tree, live)) else live
    return sha(
        json.dumps(c, sort_keys=True).encode()
        + "".join([p.read_text(encoding="utf8") for p in files[:2]] + sources).encode()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["plan", "run", "report", "verify"])
    ap.add_argument("--profile", default="full", choices=["full", "smoke", "quick"])
    ap.add_argument("--jobs", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    p = args.profile
    c = read("configs/" + p + ".yaml")
    root = Path("." if p == "full" else "profiles/" + p)
    runs = root / "runs"
    runs.mkdir(exist_ok=True, parents=True)
    sig = fingerprint(c)
    path = runs / "weights" / sig
    if args.action in ("run", "plan"):
        tic = clock()
        d, i = prepare(c["domains"], p == "smoke", args.data_dir)
        elapsed = clock() - tic
        g = groups(d, i, c)
        df = plan(c, g)
        csv(runs / "plan.csv", df)
        dump(root / "data/manifest.json", i)
        frozen = runs / "freeze.json"
        if not frozen.exists() or read(frozen)["digest"] != sig:
            dump(
                frozen,
                dict(
                    utc=str(pd.Timestamp.now(tz="UTC")),
                    digest=sig,
                    config=c,
                    load_seconds=elapsed,
                    protocol=sha(Path("docs/protocol.md").read_bytes()),
                ),
            )
        print(sig, df.kind.value_counts(), flush=True)
        if args.action == "plan":
            return
        blind = runs / "blind.json"
        if (
            not blind.exists()
            or read(blind).get("digest") != sig
            or not (runs / "rank.csv").exists()
            or sha((runs / "rank.csv").read_bytes()) != read(blind)["sha256"]
        ):
            rank(g, c, runs)
            dump(
                blind,
                dict(
                    locked_utc=str(pd.Timestamp.now(tz="UTC")),
                    digest=sig,
                    sha256=(runs / "rank.sha256").read_text(),
                ),
            )
        if p == "full":
            save(
                "README.md",
                b"# TransferTime\n\nIncomplete run. Check runs/journal.log against runs/plan.csv.\n",
            )
        dump(
            root / "results/completion.json",
            dict(status="running", planned=len(df), digest=sig),
        )
        print("Blind ranks locked", flush=True)
        execute(df, g, c, path, args.jobs, runs / "journal.log")
        from .evaluation import collect

        collect(root, c, g, path, df)
    if read(runs / "freeze.json")["digest"] != sig:
        raise ValueError("Stale protocol or code")
    from .archive import restore
    restore(root)
    from .reporting import report, verify

    if args.action == "verify":
        verify(root, c)
    else:
        report(root, c)


if __name__ == "__main__":
    main()

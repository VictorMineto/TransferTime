"""Compare a clean second experiment, ignoring container timestamps."""

from pathlib import Path
import hashlib, json, sys, zipfile

other = Path(sys.argv[1])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare(folder):
    with zipfile.ZipFile(folder / "results/predictions.npz") as z:
        return {k: digest(z.read(k)) for k in sorted(z.namelist())}


x = compare(Path("."))
y = compare(other)
assert x == y
checks = {}
for f in [
    "runs/plan.csv",
    "runs/rank.csv",
    "results/series.csv",
    "results/horizons.csv",
    "results/selection.csv",
    "results/learning.csv",
    "results/transfer.csv",
    "results/thresholds.csv",
]:
    h = digest(Path(f).read_bytes())
    assert h == digest((other / f).read_bytes()), f
    checks[f] = h
evidence = dict(
    identical_arrays=len(x),
    digest=digest(json.dumps(x).encode()),
    identical_files=checks,
    environment="Independent CPython 3.11 venv, pip install -r requirements-lock.txt, pip install -e . --no-deps, four workers, empty task cache, same verified inputs",
    task_count=sum(1 for line in (other / "runs/journal.log").open()),
)
print(json.dumps(evidence, indent=2))

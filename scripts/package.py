"""Package a local release and verify the extracted bytes."""

from pathlib import Path
import tempfile, zipfile, hashlib, json

root = Path.cwd()
archive = root.parent / "TransferTime.zip"
files = [
    p
    for p in root.rglob("*")
    if p.is_file()
    and not any(
        k
        in {
            "__pycache__",
            ".pytest_cache",
            ".venv",
            ".git",
            "weights",
            "raw",
            ".ipynb_checkpoints",
        }
        or k.endswith(".egg-info")
        for k in p.relative_to(root).parts
    )
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).digest()


with zipfile.ZipFile(
    archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
) as z:
    for p in sorted(files):
        z.write(
            p,
            "TransferTime/" + p.relative_to(root).as_posix(),
            compress_type=(
                zipfile.ZIP_STORED if p.suffix == ".npz" else zipfile.ZIP_DEFLATED
            ),
        )
with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
    z.extractall(tmp)
    extracted = Path(tmp) / "TransferTime"
    assert all(sha(extracted / p.relative_to(root)) == sha(p) for p in files)
    assert len(list((extracted / "notebooks").glob("*.ipynb"))) == 7
    assert len(list((extracted / "figures").glob("0*"))) == 9
    for file in [
        "demo/index.html",
        "src/transfertime/cli.py",
        "results/completion.json",
        "results/predictions.npz",
        "runs/plan.csv",
        "README.md",
        "tests/test_protocol.py",
        "configs/preformat.json.gz",
    ]:
        assert (extracted / file).stat().st_size > 0
print(
    json.dumps(
        dict(
            extracted=True,
            all_files_byte_equal=True,
            checked=len(files),
            size_bytes=archive.stat().st_size,
            command="python scripts/package.py",
        )
    )
)

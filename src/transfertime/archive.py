"""Reassemble the published evaluation arrays without a network dependency."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def restore(root=Path(".")):
    dest = root / "results/predictions.npz"
    parts = dest.parent / "parts"
    if dest.exists() or not parts.exists():
        return dest
    expected = json.loads((root / "runs/artifacts.json").read_text())["results/predictions.npz"]
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
        for part in sorted(parts.glob("[0-9][0-9][0-9]")):
            chunk = part.read_bytes()
            digest.update(chunk)
            handle.write(chunk)
    if digest.hexdigest() != expected:
        temp.unlink()
        raise ValueError("Prediction parts are incomplete or damaged. Restore results/parts from Git.")
    temp.replace(dest)
    return dest


if __name__ == "__main__":
    print(restore())

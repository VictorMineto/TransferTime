# Reproduction guide

Use the cloned or extracted TransferTime directory as working directory. The tested platform is CPython 3.11.18 on Linux x86-64, PyTorch 2.8 CPU. A clean second virtual environment reproduced the entire original grid. The dependency list targets this platform. On Windows use Python 3.11 and activate with .venv\Scripts\Activate.ps1. The source and notebook paths are relative. Other systems have not been independently tested.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m transfertime.cli verify --profile full
python -m transfertime.cli report --profile full
python -m transfertime.cli verify --profile full
```

The first verification checks the distributed files before a refresh. Reporting reads stored predictions, learning curves, signal extracts and feature snapshots, with no network or retraining. The demo opens by double-click without Python. The first verify, report or pytest invocation reassembles results/predictions.npz from the numbered files in results/parts and checks its SHA-256. Allow 170 MB of extra disk space. The archive excludes raw inputs, task checkpoint bundles and virtual environments. Keep an unmodified copy to compare timings. Allow several GB of temporary space for installation and training.

## Refit

```bash
python -m transfertime.cli run --profile smoke
python -m transfertime.cli run --profile quick
python -m pytest -q
python -m transfertime.cli plan --profile full
python -m transfertime.cli run --profile full --resume
python -m transfertime.cli report --profile full
python -m transfertime.cli verify --profile full
```

The first real run downloads only the named CSV files from the pinned HTTPS URLs. Alternatively place the four original files under data/raw and run with --data-dir data/raw. SHA-256 and exact sizes reject error pages and truncated responses. Smoke and quick live under profiles. Synthetic inputs are confined to tests and smoke. The quick integration test skips until quick exists.

Use the same run command to resume. Each worker writes a temporary bundle then replaces the destination and records its SHA-256. A failed task restarts from its beginning. Source tasks finish before downstream tasks. Results are collected again from the valid cache. Without a local cache the archive retrains to regenerate weights. Bundle names use the plan ID under runs/weights and the freeze digest. For a memory-limited host append --jobs 1. If a worker is killed and progress stops, interrupt the parent and resume with fewer workers. The append-only journal records completed computation IDs. The three analysis rows are checked through output tables.

The original training source snapshot is compressed in configs/preformat.json.gz. Pretty-printing occurred after training. The digest uses the original bytes only when all five module syntax trees match. Configuration, input checksums, protocol and any semantic code change affect the digest. A new experiment should use a separate directory to preserve the original report. Ranks are recorded before training. Validation never reads later forecast scores. File hashes detect accidental changes, not malicious regeneration of the whole evidence chain.

## Additional checks

* Run `python -m transfertime.pilot` to recreate source-only validation traces. The pilot has separate timing and does not change the frozen settings.
* Run `python scripts/plateau.py` after downloading the data for the additional 6,000-step sensitivity analysis. Then rerun report and verify. This is outside the 2,375 primary tasks.
* Run `python scripts/notebooks.py` to regenerate the seven notebooks. Each uses a fresh in-process IPython kernel in a separate interpreter. This avoids restricted socket binding. The hosted runner defaults to a plan preview. The Drive branch requires Colab and is untested. Local CPU is sufficient.
* For the optional browser audit install Playwright separately and its Chromium build, or set CHROME to a local Chromium executable. Run `python scripts/check_browser.py`. This check used Playwright with Chromium Headless Shell 137 in offline mode. It writes review screenshots one directory above the project.
* To compare two sibling copies after refitting the second, run `python scripts/compare.py ../replica` from the first. It checks decompressed array bytes and core tables. Floating-point comparisons on other hardware should allow 1e-6 absolute and relative tolerances for predictions before investigating drift. Timing and serialization timestamps vary.
* Read the six analysis notebooks in order. The standard verification also checks every task MAE against original-scale predictions, group alignment, emitted files and the embedded demo data. The test suite checks restart after a corrupt checkpoint. Source code is under src/transfertime.

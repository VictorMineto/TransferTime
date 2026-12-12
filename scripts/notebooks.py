"""Generate compact, executable reading companions with a fresh kernel each."""

import nbformat as nb
import subprocess, sys
from pathlib import Path
import json

folder = Path("notebooks")
folder.mkdir(exist_ok=True)
setup = """from pathlib import Path
import pandas as pd, numpy as np
from IPython.display import display, Image
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
def table(name):
    return pd.read_csv(root / 'results' / (name + '.csv'))
def show(name):
    display(Image(filename=str(root / 'figures' / (name + '.png')), width=820))
"""
books = [
    (
        "01_data_and_signal_analysis",
        "Read the past",
        "A budget counts training origins. Each label needs 24 steps and each input needs 96 steps. The first example changes all future values and checks that the context stays identical.",
        """from transfertime.data import norm, L
w = np.arange(120, dtype=float)
z, mu, sd = norm(w)
w[L:] += 900
assert np.array_equal(norm(w)[0][:L], z[:L])
np.testing.assert_allclose(z[:L]*sd+mu, w[:L], atol=1e-5)
display(table('budgets').query('budget == 10'))
show('02_signals_and_spectra')""",
        "Look for daily structure around 0.042 cycles per observation. The exchange panel has no hourly interpretation.",
    ),
    (
        "02_models_and_transfer",
        "What is aligned?",
        "The kernel compares distributions of representations. The same batch has zero discrepancy. A shifted batch changes the penalty even without forecast labels.",
        """import torch
from transfertime.models import mmd, TCN
torch.manual_seed(17)
x = torch.randn(16, 96)
z = TCN().encode(x)
print(z.shape, float(mmd(z,z,2).detach()), float(mmd(z,z+1,2).detach()))
display(table('timing').query("net=='TCN'"))
show('09_latent_space')""",
        "Only the forecast heads change in frozen training. A common PCA can illustrate a shift but cannot establish better accuracy.",
    ),
    (
        "03_data_efficiency",
        "Do fewer labels suffice?",
        "Compare each series to its own scratch model at 100%. The crossing rule does not interpolate.",
        """from transfertime.evaluation import gain
print('Illustrative gain for MAE 3 versus 4', gain(3,4))
a = table('thresholds').query("net=='TCN' and method=='fine' and source==target")
display(pd.crosstab(a.target,a.hit))
show('03_data_efficiency')""",
        "A 1% crossing compares to a 150-update reference. It does not imply 99% less total history, compute or calendar time.",
    ),
    (
        "04_transfer_matrix",
        "Direction matters",
        "Read rows as sources. A negative value means the pretrained initialization hurts at the same target update count.",
        """from transfertime.reporting.plots import core
a = core(table('transfer'))
display(a.pivot(index='source', columns='target', values='gain').round(2))
display(a.nsmallest(2,'gain'))
show('05_forecast_examples')""",
        "The examples are selected by full panel performance, while each plotted series is only the first channel at seed 17.",
    ),
    (
        "05_source_selection",
        "Picking without future scores",
        "Ranks are committed using development windows. Regret is the gap to a retrospective oracle in units of scratch error.",
        """from transfertime.reporting.plots import focus
a = focus(table('selection'))
display(a.query("metric=='spectral'")[['target','choice','error','oracle','regret','spearman']])
display(table('selector_summary').query("metric=='spectral'"))
show('07_source_regret')""",
        "Compare the all and outside pools. Removing same-domain candidates changes both the feasible choices and the oracle.",
    ),
    (
        "06_conclusions",
        "Would you deploy it?",
        "Check the simplest viable alternative and training cost before attributing improvements to transfer.",
        """from transfertime.evaluation import gain
display(table('hypotheses'))
a = table('relative').query("budget==10 and (method=='base' or (net=='TCN' and (method=='long' or (method=='fine' and source==target))))")
display(a.pivot(index='target',columns=['net','method'],values='vs_TCN').round(2))
show('08_learning_curves')""",
        "A positive paired gain is conditional on the scratch schedule. Test stronger baselines on a new chronological holdout before deployment.",
    ),
    (
        "run_full_colab",
        "Resume the CPU benchmark",
        "Open the extracted project root in Jupyter. In Colab, place the extracted TransferTime folder in MyDrive first. The runner persists checkpoints there. The default dry run checks the plan. Set TRAIN to True to launch. Use a Python 3.11 runtime matching the lock for exact reproduction.",
        """from pathlib import Path
import os, sys, subprocess
if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/TransferTime')
    subprocess.check_call([sys.executable,'-m','pip','install','-r','requirements-lock.txt'])
    subprocess.check_call([sys.executable,'-m','pip','install','-e','.','--no-deps'])
elif Path.cwd().name == 'notebooks':
    os.chdir('..')
import pandas as pd
plan = pd.read_csv('runs/plan.csv')
print(plan.kind.value_counts())
TRAIN = False
if TRAIN:
    subprocess.check_call([sys.executable,'-m','transfertime.cli','run','--profile','full','--resume','--jobs','2'])
    subprocess.check_call([sys.executable,'-m','transfertime.cli','verify','--profile','full'])""",
        "The optional hosted branch needs Drive access. All measured experiments used local CPU.",
    ),
]
log = {}
for name, title, intro, code, end in books:
    book = nb.v4.new_notebook(
        metadata={
            "kernelspec": dict(
                name="python3", display_name="Python 3", language="python"
            )
        }
    )
    book.cells = [
        nb.v4.new_markdown_cell("# " + title + "\n\n" + intro),
        nb.v4.new_code_cell(("" if name.startswith("run") else setup) + code),
        nb.v4.new_markdown_cell(end),
    ]
    nb.write(book, folder / (name + ".ipynb"))
    subprocess.check_call(
        [sys.executable, "scripts/kernel.py", str(folder / (name + ".ipynb"))]
    )
    log[name] = (
        "clean kernel, dry run" if name.startswith("run") else "clean kernel, executed"
    )
    print(name, flush=True)
Path("runs/notebooks.json").write_text(json.dumps(log, indent=2))

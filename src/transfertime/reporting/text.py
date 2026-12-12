from .plots import *
from ..data import save


def md(frame):
    def cell(x):
        return f"{x:.2f}" if isinstance(x, float) else str(x)

    return "\n".join(
        "| " + " | ".join(map(cell, row)) + " |"
        for row in [frame.columns, ["---"] * len(frame.columns), *frame.values.tolist()]
    )


def headline(c, a, sel):
    p = core(a)
    e = p.query("source=='E' and target=='E'").iloc[0]
    bad = p.loc[p.gain.idxmin()]
    sp = focus(sel).query("metric=='spectral'")
    return f"""# TransferTime

**Can a model trained on other time series help forecast a new one with little history?**

Imagine a new electricity meter. You want to predict tomorrow’s demand from the last four days. You could train a model using only this meter, or start with one that has already learned consumption patterns from other meters. Would that head start help? What if the model learned from road traffic or exchange rates instead?

TransferTime tests those choices in PyTorch. It measures **how much target history is needed**, **which transfers help or hurt**, and **whether past signals can guide the choice of a source**.

{'Synthetic pipeline check' if c['profile']=='smoke' else 'Real data'} · {len(c['seeds'])} random seed{'s' if len(c['seeds'])>1 else ''} · {c['profile']} benchmark

## Same meter, different training data

Both charts show the same electricity meter over the same four days. The dark line is the actual demand. Orange shows a model trained from scratch. Blue shows the model after pretraining and fine-tuning.

![Forecast examples for an electricity meter with two different sources](figures/05_forecast_examples.png)

With 10% of the available training windows and 150 updates on the target, pretraining on **other electricity meters reduced average error by {e.gain:.2f}%**. Pretraining on **{'exchange rates' if bad.source=='X' else labels[bad.source].lower()} increased it by {-bad.gain:.2f}%**.

The figures illustrate one meter and one random seed. The percentages summarize all test dates, target meters and seeds. Error means the mean absolute difference between the forecast and the observation (MAE).

[Open the offline explorer](demo/index.html) after downloading the project. Choose a source, target, network, strategy and budget. Click a matrix cell to compare forecasts on identical dates.

## How the experiment works

1. **Prepare four datasets.** Electricity demand, road occupancy and weather measurements use hourly observations. Exchange rates keep their original sequence of observations.
2. **Separate the series.** Within each dataset, one group of channels provides source data for pretraining. A different group supplies the target series to forecast. Even Electricity → Electricity uses different meters.
3. **Forecast 24 values at once.** Each model reads 96 past observations. The first 70% of the timeline provides training windows, the next 10% selects source checkpoints, and the final 20% measures forecast error. Each new forecast uses only observations already available.
4. **Vary the amount of history.** The full experiment uses 1%, 5%, 10%, 25%, 50% and 100% of the training windows. Smaller budgets keep the most recent windows. Every method forecasts the same test dates.

The full benchmark compares **LSTM** (recurrent memory), **TCN** (causal convolutions) and **N-BEATS** (successive corrections to a forecast). Four simpler alternatives provide a reality check. They repeat the latest observation, repeat a previous cycle, fit Ridge regression or decompose the series with DLinear.

| Strategy | What happens on the target series? |
| --- | --- |
| Scratch | Train a randomly initialized network. |
| Zero-shot | Use the source model without changing its weights. |
| Frozen encoder | Keep the learned features and train a new output layer. |
| Fine-tuning | Start from the source weights and update the entire network. |
| Fine-tuning + MMD | Also encourage similar feature distributions on source and target data. |

## Which source works best?

Read each **row** as the source and each **column** as the target. Blue means the pretrained model made smaller errors than the same network trained from scratch. Red means it made larger errors. Each cell averages percentage changes calculated separately for each channel and seed.

![TCN fine-tuning gains at 10% and 100% of the target training windows](figures/04_transfer_matrix.png)

To choose a source before seeing future outcomes, the experiment compares five measures of signal similarity. One compares the strength of repeating patterns at different frequencies. At 10% history, this **spectral rule** selected a best source for **{int(sp.hit.sum())} of {len(sp)} targets** with the TCN. Its average gap to the best possible choice was {100*sp.regret.mean():.2f} percentage points of scratch error, compared with {100*(sp.uniform-sp.oracle).mean():.2f} for a random choice.

## How much history is enough?

The curves compare models pretrained within the same dataset. Values above zero mean lower error than training from scratch at that budget. The shaded band shows a 95% interval obtained by resampling consecutive blocks of test dates.

![How the TCN advantage varies with the amount of training history](figures/03_data_efficiency.png)

"""


def write(root, c, a, sel):
    out = root / "results"
    D = c["domains"]
    p = core(a)
    s = focus(sel)
    sp = s[s.metric == "spectral"]
    rel = pd.read_csv(out / "relative.csv")
    base = rel.query("method=='base' and budget==10").pivot(
        index="target", columns="net", values="vs_TCN"
    )
    ft = (
        rel.query("method=='fine' and net=='TCN' and budget==10 and source==target")
        .set_index("target")
        .vs_TCN
    )
    base["Fine"] = ft
    base["Long scratch"] = rel.query("method=='long'").set_index("target").vs_TCN
    intro = headline(c, a, sel)
    extra = ""
    if (out / "plateau.csv").exists():
        ext = pd.read_csv(out / "plateau.csv")
        if len(ext) == 6:
            means = ext.groupby("target").fine_vs_long.mean()
            extra = f"""In an exploratory 6,000-update check, the short fine-tuned TCN had **{-means.E:.2f}% more error on Electricity and {-means['T']:.2f}% more on Traffic** than the longer scratch model. Training time changes the answer."""

    if c["profile"] == "full":
        hits=pd.read_csv(out/"thresholds.csv").query("method=='fine' and net=='TCN' and source=='E' and target=='E'")
        count=int((pd.to_numeric(hits.hit,errors="coerce")==1).sum())
        intro += f"""For **{count} of {len(hits)} electricity meters**, the fine-tuned TCN reached the error of the full-history scratch model with just 1% of the training windows. Both received 150 target updates. The smaller budget still required 301 observations per meter, including the input history.

## Does pretraining always win?

**The answer depends on how long you can train.** A simple forecast repeating the previous day beat the adapted TCN on Electricity. On Traffic, extending scratch training to 1,500 updates also reversed the result.

{extra}

The spectral rule chose the target’s own domain every time. With only four datasets, these results cannot establish that spectral matching generalizes to a new industry.

## Explore the project

* [Detailed results](docs/results.md) include all baseline comparisons, uncertainty intervals, training times and source selection controls.
* [Six analysis notebooks](notebooks/) walk through the data, models and conclusions. [Python source](src/transfertime/) contains the reusable implementation.
* [Data sources](data/manifest.json), [experimental protocol](docs/protocol.md), [design decisions](docs/decisions.md) and [papers](docs/literature.md) explain the methodology.

## Run locally

Use a Python 3.11 virtual environment. The saved forecasts let you verify the results without training.

```bash
git clone https://github.com/VictorMineto/TransferTime.git
cd TransferTime
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m transfertime.cli verify --profile full
python -m pytest -q
```

Run a smaller experiment on real Electricity and Traffic data, then reproduce the full benchmark if needed.

```bash
python -m transfertime.cli run --profile quick
python -m transfertime.cli run --profile full --resume
```

See the [reproduction guide](docs/reproduction.md) and [verification record](results/completion.json).
"""
    save(root / "README.md", intro.encode())
    if c["profile"] != "full":
        return
    mat = a[
        (a.source.str.len() == 1) & a.method.isin(["fine", "mmd", "zero", "frozen"])
    ]
    diag = mat[mat.source == mat.target]
    rows = []
    for scope, x in [
        ("All", mat),
        ("Hourly", mat[(mat.source != "X") & (mat.target != "X")]),
    ]:
        v = x[x.source == x.target]
        for n in ["All"] + c["nets"]:
            f = v if n == "All" else v[v.net == n]
            u = x if n == "All" else x[x.net == n]
            b = u[(u.method == "fine") & u.budget.isin([10, 100])]
            rows.append(
                [
                    scope,
                    n,
                    *[
                        f[(f.method == m) & (f.budget == k)].gain.mean()
                        for m in ["fine", "frozen"]
                        for k in [1, 100]
                    ],
                    *[
                        100 * (b[(b.source == b.target) == same].gain > 0).mean()
                        for same in [True, False]
                    ],
                ]
            )
    summary = pd.DataFrame(
        rows,
        columns=[
            "Scope",
            "Network",
            "Fine 1",
            "Fine 100",
            "Frozen 1",
            "Frozen 100",
            "Intra wins %",
            "Cross wins %",
        ],
    )
    csv(out / "hypotheses.csv", summary)
    cost = pd.read_csv(out / "cost.csv").merge(pd.read_csv(root / "runs/plan.csv"))
    costs = (
        cost[cost.source.str.len() == 1]
        .groupby(["net", "method"])[
            ["total", "trainable", "load", "train", "inference"]
        ]
        .median()
        .reset_index()
    )
    csv(out / "timing.csv", costs)
    thresholds = pd.read_csv(out / "thresholds.csv")
    h = thresholds.query("method=='fine' and net=='TCN' and source==target")
    h = pd.crosstab(h.target, h.hit).reset_index()
    q = sel.query("net=='TCN' and method=='fine' and budget==10").copy()
    q["uniform_regret"] = q.uniform - q.oracle
    compare = (
        q.groupby(["pool", "mode", "metric"])[
            ["regret", "uniform_regret", "hit", "harmful", "spearman"]
        ]
        .mean()
        .reset_index()
    )
    compare[["regret", "uniform_regret", "hit", "harmful"]] *= 100
    csv(out / "selector_summary.csv", compare)
    m = diag.query("net=='TCN' and budget==10").pivot(
        index="target", columns="method", values="gain"
    )
    u = a.query("net=='TCN' and method=='control'").set_index("target")
    m["lambda0"] = u.gain
    stats = pd.read_csv(out / "statistics.csv")
    stat = (
        stats.groupby(["domain", "side"])
        .agg(
            channels=("channel", "size"),
            missing=("missing", "sum"),
            zeros=("zero_fraction", "mean"),
            extremes=("extreme_count", "sum"),
            dropped=("dropped_windows", "max"),
        )
        .reset_index()
    )
    budgets = pd.read_csv(out / "budgets.csv")
    cst = (
        cost.query(
            "net=='TCN' and method in ['fine','mmd'] and source.str.len()==1",
            engine="python",
        )
        .groupby("method")
        .train.median()
    )
    doc = f"""# Results and diagnostics

E Electricity, T Traffic, W Weather, X Exchange. All percentages below refer to reductions in channel MAE against matched random initialization unless indicated. Three seeds share test dates.

## A. How much history?

{md(summary)}

Within-domain mean gains at 1% and 100% use equal target weights. The last columns count positive aggregate fine-tuning cells at 10% and 100% across networks and directed pairs. Hourly excludes both inbound and outbound X.

The apparent low-budget advantage shrinks from {summary.iloc[0,2]-summary.iloc[0,3]:.2f} points to {summary.iloc[4,2]-summary.iloc[4,3]:.2f} points when X is removed. LSTM is a counterexample to a universal low-budget advantage. The frozen head typically trails full tuning. Its average hourly gain actually increases across the two endpoints. A reset head and a short training schedule confound representation quality with optimization speed.

![Efficiency](../figures/03_data_efficiency.png)

### First budget reaching full scratch

{md(h)}

Counts of within-domain TCN target channels, based on seed-mean MAE. Unobserved crossings are marked “not reached” in [the channel table](../results/thresholds.csv). The smallest budget still includes context and labels. The threshold is short-run scratch, and a crossing does not guarantee success at all larger budgets.

{md(budgets[budgets.budget.isin([1,10,100])][['target','budget','windows','unique_points','elapsed_steps','excluded','test_origins','test_excluded']])}

## B. Direction and robustness

{md(p[['source','target','gain','median','negative','seed_sd','low','high']])}

TCN, fine-tuning, 10%. Median uses seed-averaged channel gains. Negative is the fraction of seed-channel losses. Seed SD describes the dispersion of channel averages. Blocks of seven test origins keep roughly a week of hourly dependence. Longer seasonal dependence can survive. X has just {int(budgets.query("target=='X'").test_origins.iloc[0])} origins and no weekly physical interpretation. Intervals exclude optimization uncertainty, model selection and multiple-comparison correction. Traffic to Exchange and Exchange to Weather both have intervals spanning zero. A narrow time interval alongside large seed SD is possible.

{md(m.reset_index())}

The mean MMD gain minus ordinary fine-tuning on the four diagonals is {(m.mmd-m.fine).mean():+.2f} points. The zero coefficient reproduces ordinary tuning within {abs(m.lambda0-m.fine).max():.6f} points. MMD requires source windows during adaptation. Median TCN duration is {cst.mmd/cst.fine:.2f} times that of fine-tuning across matched panel tasks. Marginal feature alignment does not enforce matching future dynamics.

### Stronger comparisons

{md(base.reset_index())}

Here each channel compares seed-mean MAEs with short TCN scratch at 10%. Long scratch uses a purged internal validation set and up to 1,500 steps. Traffic reverses the short-run comparison. Electricity has a strong daily repetition baseline. Exchange persistence is competitive. These comparisons matter when the goal is forecast accuracy rather than adaptation speed.

{extra}

This extra check followed the original evaluation because several validation minima were near the 1,500-step cap. It reuses the same 10% split, 23-origin purge, three seeds and validation rule, with up to 6,000 updates. Some minima remain near the end. There is no claim of asymptotic convergence. See the [per-seed results](../results/plateau.csv). The transfer arm still uses 150 target updates. This is a sensitivity analysis, with unequal training costs.

![Training](../figures/08_learning_curves.png)

Ten-step mean train loss and source validation markers. The post-transfer path starts from a checkpoint selected only on S.

![Features](../figures/09_latent_space.png)

One PCA on four sets of 128 training examples (source and target before and after). Coordinates are descriptive. This projection cannot validate a causal mechanism.

## C. Can a source be picked blind?

{md(compare)}

Regrets in percentage points of scratch MAE, hit and harmful in percent. Spearman is the mean within-target correlation between distance and gain. Negative correlations favor nearby sources. Unavailable correlations are omitted. The panel pool has four sources, the subset pool has eight four-channel sources drawn only from Electricity and Traffic. Outside excludes all sources from the target domain. For W and X it leaves the subset pool unchanged.

![Distances](../figures/06_similarity_gain.png)

![Regret](../figures/07_source_regret.png)

When same-domain candidates are removed, spectral regret is {compare.query("pool=='panel' and mode=='outside' and metric=='spectral'").regret.iloc[0]:.2f} points. The window kernel picks the best outside source for all four targets. This comparison across five selectors is exploratory.

The spectral selector and Wasserstein both recover the own-domain rule for these four targets. Weather beats Exchange on Exchange, illustrating that the diagonal can miss the oracle. The subgroup experiment weakens the spectral result. The eight groups do not create eight independent domains. See [all controls](../results/selection.csv) and [locked ranks](../runs/rank.csv). Oracle scores are retrospective. A selector using T history to choose a zero-shot checkpoint consumes more information than a fixed zero-shot model.

## Signal audit

{md(stat)}

First S and T channels below. S uses development, T uses the final 10% budget. Extremes count values outside three interquartile ranges beyond either quartile. Zero fraction averages channels. Dropped counts refer to the synchronized mask. [Per-channel units and statistics](../results/statistics.csv) avoid averaging physical magnitudes.

![Time series](../figures/02_signals_and_spectra.png)

![Diagnostics](../figures/eda.png)

Electricity and Traffic show daily peaks around 1/24 cycle per observation on both sides. Weather compares physically different quantities from one site. Pressure, temperature, density and humidity are related. Exchange levels concentrate power at low frequencies despite distinct rate scales. Source and target traces have different endpoints in length and the 144-point extracts are independently standardized. See [decisions](decisions.md).

## CPU accounting

{md(costs.fillna('–'))}

Medians in seconds per task, excluding subsets. Load includes checkpoint and window preparation, train includes validation and any feature capture, inference follows a warm-up batch. Missing neural parameter counts indicate analytical methods. [Task timings](../results/cost.csv) include the subgroup pretraining. Total pretraining worker time {cost[cost.method=='pre'].train.sum():.1f} seconds. Overlapping workers make this different from elapsed time.
"""
    save(root / "docs/results.md", doc.encode())

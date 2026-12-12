import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA
from scipy.signal import welch
from ..evaluation import *
from ..distances import standard
from ..data import names

blue = "#225bb4"
orange = "#be530c"
teal = "#00786d"
ink = "#172c43"
labels = dict(E="Electricity", T="Traffic", W="Weather", X="Exchange")


def focus(a):
    return a.query(
        "net=='TCN' and budget==10 and method=='fine' and pool=='panel' and mode=='all'"
    )


def core(a):
    return a.query(
        "net=='TCN' and budget==10 and method=='fine' and source.str.len()==1",
        engine="python",
    )


def unit(t):
    return dict(E="load units", T="occupancy", W="g/m³", X="rate")[t]


def figures(root, c, table, sel):
    D = c["domains"]
    out = root / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bfccd5",
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "svg.fonttype": "none",
            "svg.hashsalt": "transfer",
        }
    )

    def finish(name):
        plt.savefig(
            out / name,
            dpi=160,
            bbox_inches="tight",
            metadata={"Date": None} if name.endswith("svg") else None,
        )
        plt.close()

    fig, ax = plt.subplots(figsize=(11, 3.7))
    ax.axis("off")
    ax.set(xlim=(0, 100), ylim=(0, 4))
    for y, side, words in [
        (2.6, "S   Source", ["Train encoder + head", "Select", "Unused"]),
        (
            1.6,
            "T   Target",
            ["Nested budgets ending here →", "Unused¹", "Rolling test"],
        ),
    ]:
        ax.text(0, y + 0.34, side, weight="bold")
        for left, w, color, word in zip(
            [15, 74, 84], [58.5, 9.5, 16], [blue, teal, ink], words
        ):
            ax.add_patch(Rectangle((left, y), w, 0.8, color=color))
            ax.text(
                left + w / 2, y + 0.4, word, ha="center", va="center", color="white"
            )
    for x, v in zip([15, 74, 84, 100], [0, 70, 80, 100]):
        ax.text(x, 3.6, str(v) + "%", ha="center")
    ax.text(
        0,
        0.99,
        "Zero-shot    lock all weights    •    Frozen    refit new heads    •    Fine / MMD    update all weights",
        weight="bold",
    )
    ax.text(
        0,
        0.41,
        "¹ No target selection. All models see the latest 96 observations at inference and predict the next 24.",
    )
    finish("01_transfer_protocol.svg")
    sig = np.load(root / "results/signals.npz")
    fig, axes = plt.subplots(
        len(D), 2, figsize=(11, 2.25 * len(D)), layout="constrained"
    )
    for t, (ax, bx) in zip(D, axes):
        for side, color in zip("ST", [blue, orange]):
            x = sig[t + side]
            y = standard(x[np.isfinite(x)])
            ax.plot(standard(x[-144:]), lw=1, color=color, label=side)
            f, v = welch(y, nperseg=96)
            bx.semilogy(f[1:], (v / v.sum())[1:], color=color)
        ax.set_title(labels[t])
        ax.set_ylabel("Context z")
        ax.legend(ncol=2, fontsize=8)
        bx.set_ylabel("Welch mass")
    axes[-1, 0].set_xlabel("Observation index")
    axes[-1, 1].set_xlabel("Cycles per observation")
    finish("02_signals_and_spectra.png")
    fig, axes = plt.subplots(
        len(D), 4, figsize=(13, 2.35 * len(D)), layout="constrained"
    )
    meta = read(root / "data/manifest.json")
    for t, (ax, bx, cx, dx) in zip(D, axes):
        for side, color, raw in zip("ST", [blue, orange], [ax, bx]):
            x = sig[t + side]
            raw.plot(x[-144:], color=color)
            raw.set_title(t + " " + side + "  " + meta[t][side][0], fontsize=10)
            raw.set_xlabel("Observation index")
            raw.set_ylabel("Native value")
            z = (x - np.nanmean(x)) / np.nanstd(x)
            cx.plot(
                range(1, 49),
                [np.nanmean(z[i:] * z[:-i]) for i in range(1, 49)],
                color=color,
            )
            dx.hist(np.diff(z), bins=40, density=True, histtype="step", color=color)
        cx.set(xlabel="Lag (observations)", ylabel="ACF")
        dx.set(xlabel="Change in z", ylabel="Density")
    finish("eda.png")
    panel = core(table)
    diag = table[(table.net == "TCN") & (table.target == table.source)]
    fig, axes = plt.subplots(
        len(D) // 2, 2, figsize=(11, len(D) * 1.65), squeeze=False, layout="constrained"
    )
    for ax, t in zip(axes.flat, D):
        ax.axhline(0, color=ink, lw=0.8)
        for m, col, ls in [
            ("fine", blue, "-"),
            ("zero", orange, "--"),
            ("frozen", teal, ":"),
        ]:
            v = diag[(diag.method == m) & (diag.target == t)].sort_values("budget")
            ax.plot(v.budget, v.gain, ls + "o", color=col, label=m)
            if m == "fine":
                ax.fill_between(v.budget, v.low, v.high, color=col, alpha=0.16)
        ax.set_xscale("log")
        ax.set_xticks(c["budgets"], labels=c["budgets"])
        ax.set(xlabel="Training origins (%)", ylabel="Gain vs scratch (%)")
        ax.set_title(labels[t])
    axes.flat[0].legend(fontsize=8, ncol=3)
    finish("03_data_efficiency.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    matrices = [
        table[
            (table.net == "TCN")
            & (table.budget == b)
            & (table.method == "fine")
            & (table.source.str.len() == 1)
        ]
        .pivot(index="source", columns="target", values="gain")
        .loc[list(D), list(D)]
        for b in [10, 100]
    ]
    limit = max(np.abs(m.values).max() for m in matrices) or 1
    for ax, m, b in zip(axes, matrices, [10, 100]):
        im = ax.imshow(m, cmap="RdBu", vmin=-limit, vmax=limit)
        for (i, j), v in np.ndenumerate(m.values):
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.56 * limit else ink,
                weight="bold",
            )
        ax.set_xticks(range(len(D)), [labels[t] for t in D], rotation=25, ha="right")
        ax.set_yticks(range(len(D)), [labels[t] for t in D])
        ax.set_title(f"TCN fine-tuning   /   {b}%")
        ax.set(xlabel="Target", ylabel="Source")
    fig.colorbar(im, ax=axes, shrink=0.73, label="Gain vs scratch (%)")
    finish("04_transfer_matrix.png")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.3), layout="constrained")
    with np.load(root / "results/predictions.npz") as z:
        for ax, row in zip(
            axes, [panel.loc[panel.gain.idxmax()], panel.loc[panel.gain.idxmin()]]
        ):
            t = row.target
            s = row.source
            for id, col, label in [
                (t, ink, "Observed"),
                (key("TCN", "scratch", "_", t, 10, 17), orange, "Scratch"),
                (key("TCN", "fine", s, t, 10, 17), blue, "Fine"),
            ]:
                ax.plot(z[id][0, :4].ravel(), color=col, label=label, lw=1.6)
            ax.set_title(
                f"{s} → {t}   /   panel {row.gain:+.1f}%   /   channel {z[t+'names'][0]} from {str(z[t+'dates'][0])[:16]}   /   seed 17",
                fontsize=10,
            )
            ax.set(xlabel="Test step", ylabel=unit(t))
            ax.legend(ncol=3, fontsize=8)
    finish("05_forecast_examples.png")
    a = focus(sel)
    ranks = pd.read_csv(root / "runs/rank.csv")
    r = ranks.query(
        "metric=='spectral' and pool=='panel' and mode=='all' and budget==10"
    ).merge(panel)
    fig, axes = plt.subplots(
        1, len(D), figsize=(11, 3), sharey=True, layout="constrained"
    )
    for ax, t in zip(axes, D):
        ax.set_title(labels[t])
        ax.axhline(0, color="#cccccc")
        for j, row in enumerate(r[r.target == t].itertuples()):
            ax.scatter(row.distance, row.gain, color=blue)
            ax.annotate(
                row.source,
                (row.distance, row.gain),
                xytext=(4, 6 if row.gain >= r[r.target == t].gain.median() else -12),
                textcoords="offset points",
            )
        ax.margins(0.2)
        ax.set_xlabel("Spectral distance")
    axes[0].set_ylabel("TCN gain at 10% (%)")
    finish("06_similarity_gain.png")
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    v = a.groupby("metric").regret.mean()
    v["uniform"] = (a.uniform - a.oracle).mean()
    v["intra"] = (a.intra - a.oracle).mean()
    v["oracle"] = 0
    v = v.sort_values()
    bars = ax.barh(
        v.index,
        100 * v,
        color=[orange if i in ["uniform", "intra"] else blue for i in v.index],
    )
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(x=0.16)
    ax.set_xlabel("Mean regret (percentage points of scratch MAE)")
    ax.set_title("TCN fine-tuning   /   10%   /   all panel sources")
    finish("07_source_regret.png")
    l = pd.read_csv(root / "results/learning.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for ax, ids in zip(
        axes,
        [
            [("pre", "E", "_", 0)],
            [
                ("fine", "E", "T", 10),
                ("scratch", "_", "T", 10),
                ("frozen", "E", "T", 10),
            ],
        ],
    ):
        for (m, s, t, b), col in zip(ids, [blue, orange, teal]):
            v = l[l.id == key("TCN", m, s, t, b, 17)]
            ax.plot(v.step, v.loss, color=col, label=m)
            if m == "pre":
                ax.scatter(v.step, v.validation, color=teal, s=12, label="Validation")
        ax.set(xlabel="Updates", ylabel="Normalized MAE")
        ax.legend()
    axes[0].set_title("Electricity pretraining")
    axes[1].set_title("Traffic   /   10%   /   TCN seed 17")
    finish("08_learning_curves.png")
    pca = PCA(2)
    u = pca.fit_transform(
        np.vstack([sig[m + k] for m in ["pre", "fine"] for k in ["E", "_T"]])
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.5), sharex=True, sharey=True, layout="constrained"
    )
    for j, ax in enumerate(axes):
        for h, col, k in zip(range(2), [blue, orange], ["Electricity S", "Traffic T"]):
            ax.scatter(
                *np.split(u, 4)[j * 2 + h].T, s=12, alpha=0.55, color=col, label=k
            )
        ax.set_title(["Pretrained", "Fine-tuned at 10%"][j])
        ax.set_xlabel("PC1")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("PC2")
    finish("09_latent_space.png")

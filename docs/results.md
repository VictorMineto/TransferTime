# Results and diagnostics

E Electricity, T Traffic, W Weather, X Exchange. All percentages below refer to reductions in channel MAE against matched random initialization unless indicated. Three seeds share test dates.

## A. How much history?

| Scope | Network | Fine 1 | Fine 100 | Frozen 1 | Frozen 100 | Intra wins % | Cross wins % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | All | 20.52 | 16.25 | 7.92 | 2.56 | 100.00 | 62.50 |
| All | TCN | 24.81 | 16.92 | 7.25 | -2.65 | 100.00 | 70.83 |
| All | NBEATS | 21.52 | 15.30 | 12.08 | 5.07 | 100.00 | 58.33 |
| All | LSTM | 15.22 | 16.53 | 4.44 | 5.27 | 100.00 | 58.33 |
| Hourly | All | 18.46 | 17.92 | 0.96 | 2.14 | 100.00 | 80.56 |
| Hourly | TCN | 21.34 | 18.74 | -5.17 | -6.30 | 100.00 | 83.33 |
| Hourly | NBEATS | 19.05 | 16.99 | 2.56 | 4.33 | 100.00 | 75.00 |
| Hourly | LSTM | 15.00 | 18.02 | 5.50 | 8.38 | 100.00 | 83.33 |

Within-domain mean gains at 1% and 100% use equal target weights. The last columns count positive aggregate fine-tuning cells at 10% and 100% across networks and directed pairs. Hourly excludes both inbound and outbound X.

The apparent low-budget advantage shrinks from 4.26 points to 0.55 points when X is removed. LSTM is a counterexample to a universal low-budget advantage. The frozen head typically trails full tuning. Its average hourly gain actually increases across the two endpoints. A reset head and a short training schedule confound representation quality with optimization speed.

![Efficiency](../figures/03_data_efficiency.png)

### First budget reaching full scratch

| target | 1.0 | 5.0 | not reached |
| --- | --- | --- | --- |
| E | 8 | 0 | 0 |
| T | 8 | 0 | 0 |
| W | 3 | 1 | 0 |
| X | 0 | 3 | 1 |

Counts of within-domain TCN target channels, based on seed-mean MAE. Unobserved crossings are marked “not reached” in [the channel table](../results/thresholds.csv). The smallest budget still includes context and labels. The threshold is short-run scratch, and a crossing does not guarantee success at all larger budgets.

| target | budget | windows | unique_points | elapsed_steps | excluded | test_origins | test_excluded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E | 1 | 182 | 301 | 301 | 0 | 219 | 0 |
| E | 10 | 1829 | 1948 | 1948 | 0 | 219 | 0 |
| E | 100 | 18293 | 18412 | 18412 | 0 | 219 | 0 |
| T | 1 | 121 | 240 | 240 | 0 | 146 | 0 |
| T | 10 | 1216 | 1335 | 1335 | 0 | 146 | 0 |
| T | 100 | 12161 | 12280 | 12280 | 0 | 146 | 0 |
| W | 1 | 60 | 179 | 179 | 0 | 73 | 0 |
| W | 10 | 602 | 721 | 721 | 0 | 73 | 0 |
| W | 100 | 5908 | 6146 | 6148 | 121 | 73 | 0 |
| X | 1 | 51 | 170 | 170 | 0 | 63 | 0 |
| X | 10 | 519 | 638 | 638 | 0 | 63 | 0 |
| X | 100 | 5192 | 5311 | 5311 | 0 | 63 | 0 |

## B. Direction and robustness

| source | target | gain | median | negative | seed_sd | low | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E | E | 24.61 | 24.84 | 0.00 | 2.35 | 22.49 | 26.18 |
| E | T | 12.73 | 12.75 | 0.00 | 2.50 | 11.61 | 13.68 |
| E | W | 9.93 | 3.49 | 0.00 | 1.78 | 8.34 | 11.69 |
| E | X | 3.98 | 4.21 | 0.25 | 6.14 | 2.32 | 5.15 |
| T | E | 16.61 | 15.68 | 0.00 | 3.06 | 15.33 | 17.62 |
| T | T | 20.41 | 21.54 | 0.00 | 3.38 | 18.97 | 21.58 |
| T | W | 7.70 | 1.85 | 0.33 | 1.62 | 4.73 | 10.57 |
| T | X | 3.19 | 0.31 | 0.33 | 5.21 | -0.62 | 6.49 |
| W | E | 2.11 | 3.16 | 0.38 | 3.60 | 0.63 | 3.21 |
| W | T | -1.55 | -1.65 | 0.67 | 2.90 | -2.92 | -0.03 |
| W | W | 11.42 | 11.86 | 0.00 | 2.24 | 9.20 | 13.40 |
| W | X | 22.00 | 21.31 | 0.00 | 6.58 | 14.16 | 28.07 |
| X | E | -39.33 | -37.26 | 1.00 | 14.86 | -42.09 | -36.95 |
| X | T | -22.76 | -18.32 | 1.00 | 11.99 | -24.49 | -20.97 |
| X | W | 1.45 | 7.18 | 0.25 | 5.25 | -1.38 | 3.95 |
| X | X | 20.94 | 21.50 | 0.00 | 8.37 | 14.47 | 26.49 |

TCN, fine-tuning, 10%. Median uses seed-averaged channel gains. Negative is the fraction of seed-channel losses. Seed SD describes the dispersion of channel averages. Blocks of seven test origins keep roughly a week of hourly dependence. Longer seasonal dependence can survive. X has just 63 origins and no weekly physical interpretation. Intervals exclude optimization uncertainty, model selection and multiple-comparison correction. Traffic to Exchange and Exchange to Weather both have intervals spanning zero. A narrow time interval alongside large seed SD is possible.

| target | fine | frozen | mmd | zero | lambda0 |
| --- | --- | --- | --- | --- | --- |
| E | 24.61 | -15.06 | 24.91 | 18.98 | 24.61 |
| T | 20.41 | -5.38 | 20.57 | 17.38 | 20.41 |
| W | 11.42 | 1.97 | 11.59 | 7.84 | 11.42 |
| X | 20.94 | 15.80 | 20.89 | 21.56 | 20.94 |

The mean MMD gain minus ordinary fine-tuning on the four diagonals is +0.15 points. The zero coefficient reproduces ordinary tuning within 0.000000 points. MMD requires source windows during adaptation. Median TCN duration is 2.24 times that of fine-tuning across matched panel tasks. Marginal feature alignment does not enforce matching future dynamics.

### Stronger comparisons

| target | DLinear | Persistence | Ridge | Seasonal | Fine | Long scratch |
| --- | --- | --- | --- | --- | --- | --- |
| E | 16.23 | -255.94 | 31.82 | 34.71 | 24.72 | 24.31 |
| T | 2.73 | -100.00 | 19.25 | 23.59 | 20.50 | 23.28 |
| W | 8.43 | 3.85 | 16.94 | 1.73 | 11.47 | 2.03 |
| X | 15.69 | 32.61 | 28.98 | 16.12 | 21.38 | 3.87 |

Here each channel compares seed-mean MAEs with short TCN scratch at 10%. Long scratch uses a purged internal validation set and up to 1,500 steps. Traffic reverses the short-run comparison. Electricity has a strong daily repetition baseline. Exchange persistence is competitive. These comparisons matter when the goal is forecast accuracy rather than adaptation speed.

In an exploratory 6,000-update check, the short fine-tuned TCN had **6.77% more error on Electricity and 18.89% more on Traffic** than the longer scratch model. Training time changes the answer.

This extra check followed the original evaluation because several validation minima were near the 1,500-step cap. It reuses the same 10% split, 23-origin purge, three seeds and validation rule, with up to 6,000 updates. Some minima remain near the end. There is no claim of asymptotic convergence. See the [per-seed results](../results/plateau.csv). The transfer arm still uses 150 target updates. This is a sensitivity analysis, with unequal training costs.

![Training](../figures/08_learning_curves.png)

Ten-step mean train loss and source validation markers. The post-transfer path starts from a checkpoint selected only on S.

![Features](../figures/09_latent_space.png)

One PCA on four sets of 128 training examples (source and target before and after). Coordinates are descriptive. This projection cannot validate a causal mechanism.

## C. Can a source be picked blind?

| pool | mode | metric | regret | uniform_regret | hit | harmful | spearman |
| --- | --- | --- | --- | --- | --- | --- | --- |
| panel | all | acf | 2.93 | 13.77 | 50.00 | 0.00 | -0.75 |
| panel | all | dtw | 16.75 | 13.77 | 0.00 | 25.00 | 0.05 |
| panel | all | kernel | 4.56 | 13.77 | 0.00 | 0.00 | -0.70 |
| panel | all | spectral | 0.27 | 13.77 | 75.00 | 0.00 | -0.85 |
| panel | all | wasserstein | 0.27 | 13.77 | 75.00 | 0.00 | -0.80 |
| panel | outside | acf | 0.56 | 13.98 | 75.00 | 0.00 | -0.88 |
| panel | outside | dtw | 12.46 | 13.98 | 0.00 | 25.00 | 0.12 |
| panel | outside | kernel | 0.00 | 13.98 | 100.00 | 0.00 | -1.00 |
| panel | outside | spectral | 0.56 | 13.98 | 75.00 | 0.00 | -0.75 |
| panel | outside | wasserstein | 4.51 | 13.98 | 75.00 | 0.00 | -0.75 |
| subset | all | acf | 2.28 | 5.21 | 50.00 | 0.00 | -0.11 |
| subset | all | dtw | 5.43 | 5.21 | 0.00 | 25.00 | 0.02 |
| subset | all | kernel | 5.33 | 5.21 | 25.00 | 0.00 | 0.39 |
| subset | all | spectral | 3.05 | 5.21 | 25.00 | 0.00 | -0.25 |
| subset | all | wasserstein | 3.61 | 5.21 | 50.00 | 25.00 | -0.13 |
| subset | outside | acf | 1.88 | 3.42 | 50.00 | 0.00 | 0.06 |
| subset | outside | dtw | 5.01 | 3.42 | 0.00 | 25.00 | 0.35 |
| subset | outside | kernel | 2.25 | 3.42 | 50.00 | 0.00 | 0.33 |
| subset | outside | spectral | 2.59 | 3.42 | 25.00 | 0.00 | -0.02 |
| subset | outside | wasserstein | 4.11 | 3.42 | 25.00 | 25.00 | 0.32 |

Regrets in percentage points of scratch MAE, hit and harmful in percent. Spearman is the mean within-target correlation between distance and gain. Negative correlations favor nearby sources. Unavailable correlations are omitted. The panel pool has four sources, the subset pool has eight four-channel sources drawn only from Electricity and Traffic. Outside excludes all sources from the target domain. For W and X it leaves the subset pool unchanged.

![Distances](../figures/06_similarity_gain.png)

![Regret](../figures/07_source_regret.png)

When same-domain candidates are removed, spectral regret is 0.56 points. The window kernel picks the best outside source for all four targets. This comparison across five selectors is exploratory.

The spectral selector and Wasserstein both recover the own-domain rule for these four targets. Weather beats Exchange on Exchange, illustrating that the diagonal can miss the oracle. The subgroup experiment weakens the spectral result. The eight groups do not create eight independent domains. See [all controls](../results/selection.csv) and [locked ranks](../runs/rank.csv). Oracle scores are retrospective. A selector using T history to choose a zero-shot checkpoint consumes more information than a fixed zero-shot model.

## Signal audit

| domain | side | channels | missing | zeros | extremes | dropped |
| --- | --- | --- | --- | --- | --- | --- |
| E | S | 16 | 0 | 0.00 | 239 | 0 |
| E | T | 8 | 0 | 0.00 | 0 | 0 |
| T | S | 16 | 0 | 0.01 | 3455 | 0 |
| T | T | 8 | 0 | 0.00 | 300 | 0 |
| W | S | 4 | 9 | 0.00 | 25 | 241 |
| W | T | 4 | 0 | 0.09 | 0 | 0 |
| X | S | 4 | 0 | 0.00 | 0 | 0 |
| X | T | 4 | 0 | 0.00 | 50 | 0 |

First S and T channels below. S uses development, T uses the final 10% budget. Extremes count values outside three interquartile ranges beyond either quartile. Zero fraction averages channels. Dropped counts refer to the synchronized mask. [Per-channel units and statistics](../results/statistics.csv) avoid averaging physical magnitudes.

![Time series](../figures/02_signals_and_spectra.png)

![Diagnostics](../figures/eda.png)

Electricity and Traffic show daily peaks around 1/24 cycle per observation on both sides. Weather compares physically different quantities from one site. Pressure, temperature, density and humidity are related. Exchange levels concentrate power at low frequencies despite distinct rate scales. Source and target traces have different endpoints in length and the 144-point extracts are independently standardized. See [decisions](decisions.md).

## CPU accounting

| net | method | total | trainable | load | train | inference |
| --- | --- | --- | --- | --- | --- | --- |
| DLinear | base | 4656.00 | 4656.00 | 0.02 | 0.10 | 0.00 |
| LSTM | fine | 5272.00 | 5272.00 | 0.01 | 0.33 | 0.02 |
| LSTM | frozen | 5272.00 | 792.00 | 0.01 | 0.18 | 0.02 |
| LSTM | mmd | 5272.00 | 5272.00 | 0.01 | 1.17 | 0.02 |
| LSTM | pre | 5272.00 | 5272.00 | 1.17 | 2.94 | – |
| LSTM | scratch | 5272.00 | 5272.00 | 0.00 | 0.38 | 0.02 |
| LSTM | zero | 5272.00 | 0.00 | 0.01 | 0.00 | 0.01 |
| NBEATS | fine | 48264.00 | 48264.00 | 0.01 | 0.31 | 0.00 |
| NBEATS | frozen | 48264.00 | 4680.00 | 0.01 | 0.15 | 0.00 |
| NBEATS | mmd | 48264.00 | 48264.00 | 0.01 | 0.48 | 0.00 |
| NBEATS | pre | 48264.00 | 48264.00 | 2.14 | 1.92 | – |
| NBEATS | scratch | 48264.00 | 48264.00 | 0.00 | 0.32 | 0.00 |
| NBEATS | zero | 48264.00 | 0.00 | 0.01 | 0.00 | 0.00 |
| Persistence | base | – | – | 0.00 | 0.00 | 0.00 |
| Ridge | base | – | – | 0.00 | 0.01 | 0.00 |
| Seasonal | base | – | – | 0.00 | 0.00 | 0.00 |
| TCN | control | 16440.00 | 16440.00 | 0.01 | 1.20 | 0.01 |
| TCN | fine | 16440.00 | 16440.00 | 0.01 | 0.40 | 0.01 |
| TCN | frozen | 16440.00 | 792.00 | 0.01 | 0.23 | 0.02 |
| TCN | long | 16440.00 | 16440.00 | 0.00 | 4.29 | 0.01 |
| TCN | mmd | 16440.00 | 16440.00 | 0.01 | 0.89 | 0.01 |
| TCN | pre | 16440.00 | 16440.00 | 0.00 | 2.47 | – |
| TCN | scratch | 16440.00 | 16440.00 | 0.00 | 0.33 | 0.01 |
| TCN | zero | 16440.00 | 0.00 | 0.01 | 0.00 | 0.02 |

Medians in seconds per task, excluding subsets. Load includes checkpoint and window preparation, train includes validation and any feature capture, inference follows a warm-up batch. Missing neural parameter counts indicate analytical methods. [Task timings](../results/cost.csv) include the subgroup pretraining. Total pretraining worker time 152.5 seconds. Overlapping workers make this different from elapsed time.

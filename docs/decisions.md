# Design decisions and limitations

## Data contract

The [dataset card](https://huggingface.co/datasets/thuml/Time-Series-Library) names THUML as the distributor and marks the collection CC BY 4.0. [Time-Series-Library](https://github.com/thuml/Time-Series-Library) is the upstream forecasting framework. The four pinned inputs appear in [the manifest](../data/manifest.json) with exact headers, SHA-256, byte counts, processed boundaries and channel lists. See also [the DLinear paper](https://arxiv.org/pdf/2205.13504) for benchmark provenance. This release includes derived measurements and evaluation slices with attribution. Original raw files are excluded. Check original provider terms before redistribution. No source mapping to individual identities is inferred.

| Panel | Original observations × channels | Audit and transformation |
| --- | --- | --- |
| Electricity | 26,304 × 321 | [UCI load panel](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) lineage. Regular benchmark hours. Meter conversion and dates of the original release cannot be recovered from these headers. Keep native load units. |
| Traffic | 17,544 × 862 | [California PeMS](https://pems.dot.ca.gov/) lineage. Hourly road occupancy fractions. No count conversion. |
| Weather | 52,696 × 21 | [Jena](https://www.bgc-jena.mpg.de/wetter/) station lineage. One duplicate at 2020-05-12 06:00, one 100-minute interval. First duplicate retained. Time grid ends at midnight after 2020. Six valid ten-minute samples per right-labeled hour, otherwise missing. |
| Exchange | 7,588 × 8 | [Multivariate time series benchmark](https://github.com/laiguokun/multivariate-time-series-data) lineage. Consecutive date labels include weekends. They cannot establish trading dates. Seven-step repetition is an index baseline only. |

No raw NaNs. Weather has −9999 in wind, maximum PAR and OT. Keep pressure, temperature, humidity, wind speed, shortwave flux, logger temperature, air density and dew point as hourly means. The replacement glyph in the SWDR header denotes the damaged squared-metre character. Avoid direction, maxima, precipitation totals, unidentified OT and redundant vapor variables. OT is a regular series elsewhere, including Exchange S. Exact device and currency assignments are unverified. No zero imputation or clipping. Extreme counts are flags. No change of sampling interval outside Weather. Gaps remove whole origins across the group. All test masks are complete. Development includes two incomplete grid hours in W T and a further wind issue in W S.

Selection of channels is a corpus construction step on the entire development portion, including for small budgets. This is a retrospective eligibility screen. No features or gradient samples outside each budget are used for adaptation. Names are panel-local. Identical development traces are removed before hashing, and an exact cross-group check runs on selected series. The tests do not rule out common factors, lagged copies or physical derivations. In particular air density and dew point depend on other station measurements. No contemporary source features enter a target forecast. A weather corpus can postdate other targets.

## Models and computation

A pilot of 1,000 steps for every source panel and network used seed 17. See [validation trajectories](../runs/pilot.json). Several hourly curves continued improving past step 500 while Exchange deteriorated earlier. Use the best checkpoint from the fixed grid of 50-step evaluations. Adaptation is deliberately short. The batch of 16 reduces CPU cost and draws channels uniformly in expectation. Same seed and target yield the same sequence of target minibatches across methods. MMD sampling has its own stream. AdamW is recreated for every task. Frozen encoders have no running normalization or stochastic layers.

The pilot gives roughly 2–3 seconds per 1,000 updates on one thread. Around 380,000 updates plus double encoding, validation, inference and I/O suggest several minutes on multiple workers. The reference CPU was an AMD EPYC 9V74 with nine logical cores visible and about 9.7 GiB RAM. Six workers left eight tasks unfinished under high memory pressure. A three-worker resume filled these gaps. Four workers completed a separate clean run. Three is the new default. Timing is wall time inside each worker. The global first load is recorded in the freeze file. Use one worker on limited RAM. No CUDA timings are claimed.

The long control holds out the last fifth of admissible 10% origins and removes 23 origins from the end of training. Validation contexts may include older labels. Validation labels cannot overlap training labels. This control trades some data for a larger optimization budget. It is an alternative training recipe, not a pure intervention on step count.

## Distances fixed before scoring

Only S development and the exact trailing T training slice are read. The [rank file](../runs/rank.csv) was hashed before predictions. Primary rankings use all four panels at 10 and 100. At other budgets distances exist for additional sources, but only measured directions are scored in A. The eight smaller groups use consecutive blocks of four S channels in published hash order. No selection model is learned.

* ACF is the pairwise finite mean product of globally standardized training values at each lag 1–48. Compare vectors by Euclidean norm.
* Welch uses complete 96-step Hann segments at 48-step spacing with a constant detrend. Normalize the 49 one-sided bins after adding 1e-15, then take Jensen–Shannon distance with natural logarithms. Frequencies are cycles per observation. The illustrative signal plot uses the first channel and finite samples only.
* Approximate first-difference Wasserstein-1 by the distance between two equal-weight grids of 257 empirical quantiles, including endpoints, after centering and scaling finite increments. Tails can strongly affect that approximation.
* Choose 12 equally spaced valid training origins, allowing repetition if necessary. Standardize each context separately. For DTW compare the final 24 values of the first four matched contexts, using absolute cost, a radius of four, three monotone moves and total cost divided by 24. Average those four values.
* Window MMD uses the 12 full contexts with a fixed Gaussian bandwidth of √96. Take the square root after clamping numerical negatives. This distance operates in input space. The adaptation loss operates on learned features with its own training-only median heuristic.

Each candidate uses the median across all S–T channel pairs. Require a complete 120-point window and usable finite spectrum. Invalid groups stop execution. Constant differences map to zero. A zero spectrum becomes uniform. Lexical order breaks distance ties. Constant rankings have undefined correlation. Each target has its own oracle in each pool. A candidate outside the pool such as own-domain in the outside analysis remains a reference only.

## Reading the files

[Series](../results/series.csv) contains native-unit errors, absolute MAE saved, MASE and paired gain. Zero-shot and fixed naive records repeat by reference ID across budgets solely for comparison. [Horizons](../results/horizons.csv) has one row per actual prediction task and channel. The NPZ uses task IDs for arrays of shape channel × origin × 24. Single domain letters index truth, the suffix dates gives the first timestamp of each forecast, names gives channel order, and a numeric suffix gives the MASE denominator at that budget. Learning records average ten training losses and store validation at its actual steps. Weight hashes cover serialized task bundles including timings and can differ across reproductions.

Bootstrap draws keep the same time indices for scratch and transfer, for all channels, all seeds and all methods of each panel. Recompute channel MAE ratios within a draw, then average. Uncertainty concerns time variation alone. Overlapping inputs, few domains, shared drivers, reuse of sources and fixed seeds limit generalization. The selector's regret is a difference of dimensionless errors. A difference of 0.01 corresponds to one percentage point of scratch MAE.

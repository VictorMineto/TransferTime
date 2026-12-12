# TransferTime

**Can a model trained on other time series help forecast a new one with little history?**

Imagine a new electricity meter. You want to predict tomorrow’s demand from the last four days. You could train a model using only this meter, or start with one that has already learned consumption patterns from other meters. Would that head start help? What if the model learned from road traffic or exchange rates instead?

TransferTime tests those choices in PyTorch. It measures **how much target history is needed**, **which transfers help or hurt**, and **whether past signals can guide the choice of a source**.

Real data · 3 random seeds · full benchmark

## Same meter, different training data

Both charts show the same electricity meter over the same four days. The dark line is the actual demand. Orange shows a model trained from scratch. Blue shows the model after pretraining and fine-tuning.

![Forecast examples for an electricity meter with two different sources](figures/05_forecast_examples.png)

With 10% of the available training windows and 150 updates on the target, pretraining on **other electricity meters reduced average error by 24.61%**. Pretraining on **exchange rates increased it by 39.33%**.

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

To choose a source before seeing future outcomes, the experiment compares five measures of signal similarity. One compares the strength of repeating patterns at different frequencies. At 10% history, this **spectral rule** selected a best source for **3 of 4 targets** with the TCN. Its average gap to the best possible choice was 0.27 percentage points of scratch error, compared with 13.77 for a random choice.

## How much history is enough?

The curves compare models pretrained within the same dataset. Values above zero mean lower error than training from scratch at that budget. The shaded band shows a 95% interval obtained by resampling consecutive blocks of test dates.

![How the TCN advantage varies with the amount of training history](figures/03_data_efficiency.png)

For **8 of 8 electricity meters**, the fine-tuned TCN reached the error of the full-history scratch model with just 1% of the training windows. Both received 150 target updates. The smaller budget still required 301 observations per meter, including the input history.

## Does pretraining always win?

**The answer depends on how long you can train.** A simple forecast repeating the previous day beat the adapted TCN on Electricity. On Traffic, extending scratch training to 1,500 updates also reversed the result.

In an exploratory 6,000-update check, the short fine-tuned TCN had **6.77% more error on Electricity and 18.89% more on Traffic** than the longer scratch model. Training time changes the answer.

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

# Production forecasting over a 365-day horizon

The planning team needed a view of production across the coming year. At Rio Tinto’s Borates Digital team, I developed a **365-day production forecasting pipeline using a Temporal Fusion Transformer**, achieving **21% lower forecast error against the prior baseline**.

My contribution covered data preparation, multi-horizon forecasting and evaluation. The work supported year-ahead production planning; the important comparison was whether the new forecast improved on the existing baseline using information available when each forecast was issued.

## My contribution and the planning question

The horizon matters: historical observations, static attributes and information known in advance have different roles. A future input should only be supplied to a forecast if it would actually be available at the time the forecast is issued.

The [Temporal Fusion Transformer paper](https://arxiv.org/abs/1912.09363) describes that distinction. The model's parameter count alone does not explain whether its forecast is useful to a planner; evaluation by horizon and against a simple baseline is more informative.

## Outcome and scope

The 21% is the reported relative forecast-error improvement from the professional project. Internal data and the training pipeline are not reproduced here. The independently runnable example below demonstrates the evaluation contract on fictional observations; its numbers are separate.

The annual planning optimizer and cash-receivables trial have their own decisions and results: [Annual planning optimization](../planning-optimization/) and [Cash forecasting trial](../cash-forecasting/).

## Public implementation: an inspectable forecasting evaluation

The companion focuses on the evaluation contract. It generates 180 daily production observations with a trend, weekday pattern, and seeded noise, then compares two methods on the same future windows:

- **Seasonal naive:** repeat the last observed week.
- **Trend plus weekday:** fit a linear trend and seven weekday effects using past observations.

The first training window contains 84 days. Thirteen successive seven-day windows provide **91 held-out predictions**; the final five observations do not form another complete window. Each origin refits the model using only preceding rows. This is a small independent reference, using synthetic production units, rather than a reproduction of the internal Transformer model.

![Rolling-origin predictions on the last 28 held-out days](figures/backtest.png)

## Results and what they establish

| Method | Mean absolute error | WAPE |
| --- | ---: | ---: |
| Previous-week baseline | 3.8145 | 2.14% |
| Trend plus weekday | 2.1790 | 1.22% |

The generator contains the trend and weekday structure that the comparison model fits. Its lower error shows that the implementation recovers that structure under this controlled setup. It does not establish a transferable industrial improvement. The professional 21% result above comes from the separate production project.

**The more useful evidence is the evaluation trail.** [results.json](results.json) retains every prediction's origin, target date, lead time, observed value, and both forecasts. That makes it possible to audit a score, compare errors by horizon, or investigate a bad week instead of accepting a single aggregate number.

### Code worth inspecting

```python
history, future = rows[:origin], rows[origin:origin+horizon]
model = fit(history)
expected = predict(model, [r['date'] for r in future])
baseline = [history[-7+i % 7]['value'] for i in range(horizon)]
```

In [demo.py](demo.py), `backtest` enforces complete, ordered daily observations; `metrics` rejects mismatched prediction lengths. The residual range shown in the next-week output is illustrative, estimated from training residuals. It would need out-of-sample coverage checks before being described as a calibrated prediction interval.

## Reproduce and review

```bash
python projects/forecasting/demo.py
python -m unittest discover -s tests -v
```

Python 3.10+ and the standard library are sufficient. [sample.csv](sample.csv) is a human-readable copy of the generated history. The checks cover temporal ordering, future-value independence, multiweek baseline lengths, missing dates, zero-volume metrics, and ordered forecast ranges.

For an operational rollout, I would examine forecast bias and error by horizon, preserve the assumptions known at each issue date, and compare performance during shutdowns or process changes. A model that performs well in a stable period may be the wrong choice when the operating regime changes. That is why the evaluation design belongs in the deliverable alongside the model.

[Professional case study](https://placenciohid.github.io/work/forecasting.html) · [Forecasting principles: rolling-origin evaluation](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation)

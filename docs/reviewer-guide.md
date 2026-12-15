# A guide to reviewing the portfolio

## Start with the decision, then inspect the evidence

| If you want to assess… | Start here | Then inspect |
| --- | --- | --- |
| Applying data science in mining | [Forecasting case](../projects/forecasting/) | `demo.py`, per-origin predictions in `results.json`, and the linked planning discussion |
| Connecting process improvement and financial controls | [Collections case](../projects/commercial-reporting/) | `reporting_controls.py`: historical positions, account/currency credit scope and unresolved rows |
| Reviewing whole payments | [Payment reconciliation](../projects/payment-reconciliation/) | Whole-document gates, Unknown states, source clearing versus bank evidence and one-count-per-document totals |
| Building a usable AI information product | [Knowledge search](../projects/knowledge-search/) | `evaluate.py`, 300-query results, browser demo, and the smaller source-traceability reference |
| Evaluation judgment | [Wine model comparison](../projects/wine-neural-networks/) | Grouped folds, training-only pipelines, probability-based metrics, and the decision to favor the simpler baseline |
| Handling operational data | [Event prediction](../projects/event-prediction/) | Observation dates, outcome windows, current-state versus future-target logic |
| Rebuilding a business planning model | [Planning case](../projects/planning-optimization/) | Dedicated product-mix LP, independent feasibility audit, infeasible commitments and local capacity sensitivity |
| Evaluating incoming-cash forecasts | [Cash forecasting](../projects/cash-forecasting/) | Dated invoice snapshots, late posting, six forecast windows, invoice-level predictions and a zero-receipt failure |
| Mathematical modeling | [Optimization](../projects/optimization/) | Objective, feasibility, exact reference, and comparison against the same constraints |
| Research interpretation | [Grouped experiments](../projects/clustering-noncompliance/) | Why uncertainty changes and why the incremental comparison needs its own numerator |
| Systems integration | [Dynamic Zoom](../projects/dynamic-zoom/) | Freshness versus completeness, bounded buffering, frame accounting, and upstream collaboration |

## The useful file pattern

Each project starts with an article in `README.md`. Maintained portable examples use `demo.py` and `results.json`; maintained real-data analyses use `analyze.py` and `analysis-results.json`. `figures/` contains charts generated from those results. `legacy/` retains original notebooks and research scripts.

The public examples favor small, inspectable implementations. Where a more sophisticated production approach is discussed, the article identifies the boundary between the professional work and the public reference. That lets a reviewer assess both the implementation and the judgment behind its claims.

## Set up and reproduce

From the repository root, compact references need Python 3.10+ and no extra packages:

```bash
python projects/forecasting/demo.py
python projects/cash-forecasting/demo.py
python projects/commercial-reporting/reporting_controls.py
python projects/payment-reconciliation/demo.py
python projects/knowledge-search/ingestion.py
python -m unittest discover -s tests -v
python tools/check_links.py
```

For the full retrieval benchmark, planning model and real-data studies, use Python 3.11+ (CI uses Python 3.13) and the optional environment:

```bash
python -m pip install -r requirements-analysis.txt
python projects/knowledge-search/evaluate.py
python projects/planning-optimization/demo.py
python projects/play-store-reviews/analyze.py
python projects/wine-clustering/analyze.py
python projects/wine-neural-networks/analyze.py
python projects/spaceship-titanic/analyze.py
python -m unittest discover -s analysis_tests -v
```

Saved results retain the applicable inputs, split definitions and environment information. The real-data analyses accept `--write` to explicitly refresh their recorded outputs. Each project README explains its specific setup and scope.

# Darío Placencio
### Data science & process improvement

I work with mining and commercial teams on forecasting, planning, reporting and automation. My experience spans operational improvement and digital delivery at BHP, data science in Rio Tinto’s Borates Digital team, and operational excellence in Commercial Services.

**[Portfolio website](https://placenciohid.github.io/) · [Résumé](https://placenciohid.github.io/assets/resume/Dario-Placencio-Resume.pdf) · [Experience & education](docs/experience.md) · [LinkedIn](https://www.linkedin.com/in/darioplacencio/) · [Contact](mailto:darioplacenciohidalgo@gmail.com)**

## Selected professional work

| Project | What I delivered | Explore |
| --- | --- | --- |
| **Production forecasting** | A 365-day forecast with **21% lower error** against the prior baseline | [Case & evaluation](projects/forecasting/) |
| **Annual planning optimization** | An Excel-to-Python model rebuild identifying **$746K confirmed savings** and a separate **$7.3M over-commitment diagnostic** | [Case, model & results](projects/planning-optimization/) |
| **Technical knowledge search** | A search platform spanning **300,000+ documents**, adopted by **four teams** | [Case & retrieval benchmark](projects/knowledge-search/) · [Try search](https://placenciohid.github.io/demos/evidence-search.html) |
| **Collections reporting** | Shared receivables reporting and an **hourly aging feed**, with historical balances and credit controls | [Case & balance calculations](projects/commercial-reporting/) |
| **Payment reconciliation** | A shared workflow connecting payment documents, invoice comparisons and exceptions | [Case & whole-payment review](projects/payment-reconciliation/) |

Further cases: [Cash-forecasting trial](projects/cash-forecasting/) · [Process improvement and delivery at BHP](projects/process-improvement/).

Professional results are identified in the cases. Public code uses fictional examples or attributed public datasets; employer code and data remain private.

## Inspect the work

- **A planning decision:** [feasible region and product mix](projects/planning-optimization/figures/product-plan.png), [solver and audit](projects/planning-optimization/demo.py).
- **A reporting control:** [historical positions and scoped credit netting](projects/commercial-reporting/reporting_controls.py), [saved positions](projects/commercial-reporting/reporting-controls-results.json).
- **An evaluation result:** [5,183-document / 300-query search benchmark](projects/knowledge-search/), including the cases where fusion underperforms BM25.

## Technical implementations & studies

[Event prediction](projects/event-prediction/) · [Capacity-constrained optimization](projects/optimization/) · [Machine learning from scratch](projects/ml-from-scratch/) · [App-review analysis](projects/play-store-reviews/) · [Wine prediction](projects/wine-neural-networks/) · [Wine clustering](projects/wine-clustering/) · [Passenger classification](projects/spaceship-titanic/) · [Grouped experiments](projects/clustering-noncompliance/) · [Dynamic Zoom collaboration](projects/dynamic-zoom/) · [Restaurant reviews](projects/yelp-reviews/).

## Run an example

The compact references use Python 3.10+ without additional packages:

```bash
git clone https://github.com/placenciohid/Resume.git
cd Resume
python projects/payment-reconciliation/demo.py
python -m unittest discover -s tests -v
```

The larger analyses use a pinned optional environment. See the [setup and review guide](docs/reviewer-guide.md) for commands and suggested files, and [evidence notes](docs/evidence.md) for datasets, evaluation scope and attribution.

## Background

I hold a **master’s in Machine Learning & Signal Processing** and a **master’s in Business Analytics** from the University of Wisconsin–Madison, plus bachelor’s degrees in Engineering Sciences and Industrial Civil Engineering. My earlier work includes mining asset-health delivery, a payroll technology investment case and published research. [Experience, education & publications →](docs/experience.md)

Original notebooks and research scripts remain in project `legacy/` folders. [Earlier file locations](docs/earlier-file-locations.md) and the [archive](archive/) preserve the history. Third-party materials retain their own terms; dataset details and the repository’s existing licensing status are recorded in the [evidence notes](docs/evidence.md).

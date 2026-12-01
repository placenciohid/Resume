# Darío Placencio
### Data science & process improvement

I work with operations and commercial teams to improve how work is planned, understood, and carried out. My experience spans process improvement and digital delivery at BHP, data science in Rio Tinto's Borates Digital team, and operational excellence in Commercial Services.

This repository brings together professional case studies and runnable technical work. Each case explains the business problem, my contribution and the result. Public implementations use fictional examples or attributed public datasets; employer data and code are kept separate.

**[Download résumé](https://placenciohid.github.io/assets/resume/Dario-Placencio-Resume.pdf) · [Portfolio website](https://placenciohid.github.io/) · [Experience & education](docs/experience.md) · [LinkedIn](https://www.linkedin.com/in/darioplacencio/) · [Contact](mailto:darioplacenciohidalgo@gmail.com)**

## Start here

- **Business impact:** [production forecasting](projects/forecasting/) and [annual planning optimization](projects/planning-optimization/).
- **Try something:** [search 200 public abstracts in your browser](https://placenciohid.github.io/demos/evidence-search.html), then [inspect the full retrieval evaluation](projects/knowledge-search/).
- **Inspect the implementation:** [receivables and payment-matching logic](projects/commercial-reporting/demo.py), with [saved results](projects/commercial-reporting/results.json).

## Professional work

### Production forecasting

Developed a **365-day production forecast with 21% lower error** against the prior baseline. The case explains the evaluation design and links to a runnable rolling-origin reference.

**[Case study & public implementation →](projects/forecasting/)**

### Annual planning optimization

Rebuilt a legacy Excel planning model as a Python linear program, identifying **$746K in confirmed savings** and a separate **$7.3M over-commitment diagnostic**.

The dedicated public companion models a fictional two-grade product mix, audits capacity use, rejects infeasible commitments and checks the value of extra processing hours.

**[Case study, runnable model & results →](projects/planning-optimization/)**

### AI search for technical knowledge

I engineered a knowledge-search platform over **300,000+ documents**, adopted by **four teams**, combining document extraction with hybrid retrieval. The public companion includes a **5,183-document, 300-query retrieval evaluation** and a browser demo, alongside the small reference for ranking and source traceability.

**[Case study & public implementation →](projects/knowledge-search/)**

### Collections reporting and historical balances

I delivered Atlantic Aluminium collections reporting and an **hourly receivables-aging feed**. The case now explains current and month-end positions, scoped credit netting and source-status exceptions. Its public companion reconstructs historical balances without combining currencies or hiding unresolved rows.

**[Case study & public implementation →](projects/commercial-reporting/)**

### Payment reconciliation and exception review

Developed a shared remittance-review workflow connecting payment documents, invoice comparisons and exceptions. The independent example traces whole-payment gates, incomplete source evidence, extracted totals and accounting clearing status.

**[Case study & runnable payment review →](projects/payment-reconciliation/)**

Further professional cases: [Process improvement and delivery at BHP](projects/process-improvement/) · [Cash-forecasting trial and dated invoice example](projects/cash-forecasting/).

Professional outcomes and public-example results are identified separately in each case. The search benchmark uses attributed SciFact records; the forecasting, planning and collections companions use fictional inputs.

## Implementations & studies

| Project | Focus | Implementation |
| --- | --- | --- |
| [Event data and rare-event modeling](projects/event-prediction/) | What was knowable at the moment of prediction? | As-of features, future-label windows, temporal gaps, train-only scaling, original neural scripts |
| [Capacity-constrained optimization](projects/optimization/) | Can two full schedules still have different value? | Exact optimum versus first fit, capacity checks, original Julia/Pyomo notebooks |
| [Machine learning from scratch](projects/ml-from-scratch/) | Why do three classifiers learn different boundaries? | Fitting logic, decision-region plots, shared held-out comparison |
| [App-review text analytics](projects/play-store-reviews/) | Does review language predict the rating? | Reproduced TF-IDF baseline on 12,495 source reviews; duplicate-text groups kept together |
| [Wine-quality prediction](projects/wine-neural-networks/) | Does a neural network earn its complexity? | Training-only grouped selection and a fixed holdout; comparison with logistic regression |
| [Chemistry-only wine clustering](projects/wine-clustering/) | Are visually different groups actually well separated? | Quality excluded from fitting; cluster separation, seed stability, and PCA variance |
| [Passenger classification](projects/spaceship-titanic/) | Does the comparison hold on entirely new travel groups? | Grouped holdout, fold-safe preparation, fixed linear and forest baselines |
| [Grouped experiments and non-compliance](projects/clustering-noncompliance/) | Is a pilot's apparent precision justified? | Store-level uncertainty and corrected incremental treatment arithmetic |
| [Dynamic Zoom contribution](projects/dynamic-zoom/) | Why can fast inference still produce lag? | Collaborative source link, frame-queue simulation, latency and dropped-frame accounting |
| [Restaurant review analysis](projects/yelp-reviews/) | What can word frequencies support? | Reviewed historical notebook, sampling and labeling decisions, visualization correction |

## Run the examples

Start from a local copy of the repository:

```bash
git clone https://github.com/placenciohid/Resume.git
cd Resume
```

Ten compact references run on Python 3.10+ with no packages or accounts:

```bash
python projects/forecasting/demo.py
python projects/cash-forecasting/demo.py
python projects/commercial-reporting/demo.py
python projects/payment-reconciliation/demo.py
python projects/knowledge-search/demo.py
python projects/optimization/demo.py
python projects/event-prediction/demo.py
python projects/ml-from-scratch/demo.py
python projects/clustering-noncompliance/demo.py
python projects/dynamic-zoom/demo.py
python -m unittest discover -s tests -v
```

For the retrieval benchmark, product-planning model, figures and four real-data analyses, use Python 3.11+ and the pinned optional environment (CI uses Python 3.13):

```bash
python -m pip install -r requirements-analysis.txt
python projects/knowledge-search/evaluate.py
python projects/planning-optimization/demo.py
python projects/play-store-reviews/analyze.py
python projects/wine-clustering/analyze.py
python projects/wine-neural-networks/analyze.py
python projects/spaceship-titanic/analyze.py
```

Additional control examples run with `python projects/commercial-reporting/reporting_controls.py` and `python projects/knowledge-search/ingestion.py`. They retain their own saved positions and ingestion manifests.

Every analysis records its dataset hash, package versions, split definition, and metrics. `--write` explicitly refreshes its saved result. [The reviewer guide](docs/reviewer-guide.md) points to the most useful files; [the evidence notes](docs/evidence.md) distinguish professional outcomes, rerun analyses, and historical outputs.

## Experience beyond the model

At BHP I coordinated **15+ specialists** on an Asset Health initiative supporting predictive maintenance for mining-truck components. Earlier, I investigated Americas payroll issues and developed an investment case that secured **$5M+ for technology upgrades**. Those roles shaped how I approach technical work: understand the process, identify what a team needs to decide, and make the implementation usable in that context.

I hold a **master's in Machine Learning & Signal Processing** and a **master's in Business Analytics** from the University of Wisconsin–Madison, plus bachelor's degrees in Engineering Sciences and Industrial Civil Engineering. My research includes publications on augmented-reality training and creativity in business economics. [Full experience, education, and publications →](docs/experience.md)

## Repository notes

Original notebooks and research scripts remain in each project's `legacy/` folder. Maintained implementations sit beside them with current articles and saved results. [Earlier file locations](docs/earlier-file-locations.md) preserve the migration trail; [the archive index](archive/) locates additional historical material.

The repository is provided for portfolio review and retains its existing licensing status. Third-party datasets and referenced implementations retain their own terms: [UCI wine data](data/public/) is attributed under CC BY 4.0 and [SciFact records](data/public/scifact/) under CC BY-SA 4.0.

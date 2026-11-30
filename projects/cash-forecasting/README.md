# Short-horizon cash forecasting trial

In Rio Tinto Commercial Services, I developed a **seven-day receivables forecasting proof of concept** and evaluated it over a **four-week trial**. Its reported weekly accuracy was **77%**. The trial provided evidence for the team to continue developing forecasting.

## The decision and my contribution

The team wanted to understand whether incoming cash could be forecast from receivables information. I developed and evaluated the proof of concept, comparing forecast receipts with actual receipts over the trial. Invoice due dates and payment dates can differ, so an invoice schedule alone does not describe payment behaviour.

## What the trial establishes

This is a completed proof of concept, rather than an ongoing production service. The 77% is the reported weekly trial measure; it is not presented as a universal accuracy guarantee, cash recovered, or working-capital saving. Four weeks is a short evaluation period. Extending the time coverage, documenting the exact scoring definition and comparing simple payment-behaviour baselines would be necessary before relying on it operationally.

## Public evaluation reference

The [forecasting reference](../forecasting/demo.py) shows rolling-origin evaluation, a seasonal baseline, and a prediction-level audit trail using a fictional production series. It is a methodological companion, not a reconstruction of the internal cash model.

```bash
python projects/forecasting/demo.py
```

The same evaluation discipline applies: retain what was known on each issue date, compare models over identical windows, and investigate error by horizon. For cash, invoice status, terms, currency and the actual receipt observation need explicit dates and definitions.

[Production forecasting](../forecasting/) · [Professional case](https://placenciohid.github.io/work/cash-forecasting.html)

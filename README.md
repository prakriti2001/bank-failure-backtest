# U.S. Bank Failure Backtest

I tested whether capitalization, profitability, and bank size could improve on a historical failure rate for early warning. This retrospective evaluation linked **377,390 quarterly FDIC reports** to listed closures and retained **367,475 eligible bank-quarter observations**. The outcome is a listed failure **1–365 days after quarter-end**.

## What the backtest found

The training period is 2010–2017. I left 2018 unused and used 2019–June 2025 as the holdout. The holdout contains **126,856 reports** and **62 positive report rows**. A single closure can correspond to several positive reports.

| Model | Pooled Brier score ↓ | Average precision ↑ |
|---|---:|---:|
| Historical rate | 0.000507 | 0.000489 |
| Logistic regression | 0.003091 | 0.011959 |
| Histogram gradient boosting | 0.000956 | 0.062522 |

Both fitted models ranked reports better than the historical baseline by average precision and produced higher pooled probability error by Brier score. I recommended deferring pilot funding pending verification of publication dates, bank histories, and a new evaluation period.

![Pooled retrospective holdout Brier scores](figures/06_brier.png)
![Pooled retrospective holdout Brier scores](06_brier.png)

The full [metrics](model_metrics.csv) also include an always-zero reference and an early-reporting-exit sensitivity analysis. [Audit totals](audit.csv) document the cohort, and [annual counts](annual_counts.csv) cover the six complete test years.

## Reproduce the analysis

Use Python 3.12. Run these commands in PowerShell from the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Expand-Archive -Path .\fdic_snapshots.zip -DestinationPath .
.\.venv\Scripts\python.exe analysis.py
```

The script reads both extracted CSVs beside `analysis.py` and writes output CSVs and charts. A successful run prints `ALL ARITHMETIC AND COHORT ASSERTIONS PASSED`. The source project used Python 3.12 and the dependency versions in `requirements.txt`.

## Data sources and limitations

- [FDIC BankFind Financials](https://api.fdic.gov/banks/docs)
- [FDIC Failed Bank List](https://www.fdic.gov/bank-failures/failed-bank-list)

The supplied financial snapshot spans 2010–2025, and September 25, 2026 was the latest listed closure in the closure snapshot. June 30, 2025 is the latest eligible reporting quarter. Report availability timestamps and verified merger histories were unavailable. The reporting-exit flag is a sensitivity proxy. These results support retrospective analysis.

The [bank reporting pipeline and Power BI dashboard](https://github.com/prakriti2001/bank-reporting-pipeline) show how I validated and presented the same source data.

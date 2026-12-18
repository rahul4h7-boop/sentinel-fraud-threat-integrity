# ◆ Sentinel: Fraud, Cyber-Threat & Data-Integrity Analytics

**A data-science toolkit for security operations.** Sentinel finds fraudulent transactions, detects
attacks in authentication logs (mapped to **MITRE ATT&CK**), and proves whether data has been
**tampered with**. Every detector is measured against labelled, injected attacks.

> **Why this project:** security teams drown in alerts and raw logs. Data science helps when it
> stays *measurable*, *explainable* and *cost-aware*. Sentinel shows all three, end to end:
> data → features → models / detections → evaluation → analyst-ready dashboard.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2-orange)
![tests](https://img.shields.io/badge/tests-9%20passing-brightgreen) ![MITRE](https://img.shields.io/badge/MITRE%20ATT%26CK-mapped-red)

---

## Results (seed 42, unseen test data)

| Area | Result |
|---|---|
| **Fraud detection** | Gradient boosting **PR-AUC 0.92** (vs 0.35 Isolation Forest, 0.25 rules); **87% recall at 82% precision**; **90% of fraud dollars caught** |
| **Cyber-threat detection** | **26 / 26** injected attacks detected across 5 attack types; **94% precision** for the rule-based detections |
| **Data integrity** | **11 / 11** tampering actions pinpointed (edits, deletions, forged rows, duplicates) with **0 false alarms** |
| **Manipulation screening** | Benford's law separates real amounts (MAD 0.0016, *close conformity*) from fabricated ones (MAD 0.0315, *nonconformity*) |

Threat detection was also checked on four other random seeds: 26/26 attacks detected every time, with 90–97% rule precision.

Open **`outputs/report.html`** for the full interactive dashboard.

---

## What's inside

### 1 · Fraudulent transaction detection (`sentinel/fraud.py`)
* **Behavioural features built only from each customer's past (no look-ahead leakage):** amount vs. personal
  baseline (z-score), velocity (1 h / 24 h counts and spend), time since last transaction, new device / country /
  merchant type, distance from home, night-time and high-risk merchant flags.
* **Three detectors compared fairly on a time-based split** (train on the past, test on the future):
  * **Rules baseline:** the hand-written rules many fraud teams start with.
  * **Isolation Forest:** unsupervised, so it needs no labels.
  * **Gradient boosting:** supervised, tuned with `TimeSeriesSplit` cross-validation and class weighting for a ~1% fraud rate.
* **Cost-based alert threshold:** chosen on a validation window to minimise *missed-fraud dollars + $5 review cost
  per alert*, so the model is tuned to business impact, not just accuracy.
* **Explainability:** permutation importance shows which behaviours drive the score.
* **Honest weaknesses:** stolen cards used in-store look like normal spending (68% recall). The dashboard reports
  recall per fraud pattern so these gaps are visible.

### 2 · Cyber-threat detection in auth logs (`sentinel/threats.py`)
| Detection | MITRE ATT&CK | Logic |
|---|---|---|
| Brute force | T1110.001 | ≥10 failures from one IP against one account in 10 min; **critical** if followed by a success |
| Password spraying | T1110.003 | one IP failing against ≥15 different accounts in 30 min |
| Impossible travel | T1078 | consecutive logins needing >900 km/h, *away from* the user's usual location (returning home doesn't alert) |
| Data exfiltration | T1048 | outbound data with robust z-score > 5 vs. the user's own median/MAD baseline |
| Off-hours privileged access | T1078.002 | admin login 00:00–05:59 from a never-seen IP |
| Behavioural anomaly | — | Isolation Forest over session behaviour: a threat-hunting queue for what no rule describes |

* Baselines are learned from **successful** sessions only, so an attacker hammering an account can't redefine "normal".
* Every alert keeps its **severity, MITRE technique, entity and triggering event ids**, so analysts can jump to the evidence.
* Entity **risk scoring** (severity-weighted) ranks which users and IPs to investigate first.

### 3 · Data integrity & manipulation (`sentinel/integrity.py`)
* **Tamper-evident ledger:** every record is chained to the previous one with **HMAC-SHA256** (like a lightweight
  blockchain audit log). Because the chain uses a secret key, an attacker who can rewrite the data can't forge it.
  Verification pinpoints each **modified, deleted, inserted or duplicated** record.
* **Data-quality controls:** duplicate ids, missing values, non-positive amounts, future timestamps, ordering breaks
  and invalid coordinates. These are the reconciliation checks run before data is trusted downstream.
* **Benford's-law screening:** a forensic-accounting test that flags fabricated or manipulated figures, scored with
  Nigrini's MAD thresholds (chi-square is over-sensitive at large sample sizes).

---

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py          # ~20 s: generates data, trains, detects, writes outputs/
python -m pytest -q             # 9 tests
open outputs/report.html
```

With Docker:

```bash
docker build -t sentinel .
docker run --rm -v "$PWD/outputs:/app/outputs" sentinel
```

**Outputs**: `report.html` (dashboard), `metrics.json`, `fraud_alerts.csv`, `threat_alerts.csv`, `integrity_findings.csv`.

## Project structure

```
sentinel/
  data_gen.py     synthetic transactions + auth logs with labelled, injected attacks
  fraud.py        leakage-safe features, 3 detectors, cost-based thresholds, explainability
  threats.py      MITRE-mapped detections, ML anomaly layer, coverage & precision evaluation
  integrity.py    HMAC hash-chain ledger, tamper simulation, quality controls, Benford's law
  report.py       single-file HTML dashboard (Plotly)
run_pipeline.py   end-to-end runner
tests/            unit tests (no look-ahead, detections fire correctly, every tamper found)
```

## Robustness across random seeds
Each seed generates a different synthetic world (customers, attacks, noise). Re-running the full pipeline:

| Seed | Fraud PR-AUC | Recall | Precision | Fraud $ caught | Attacks detected | Tampering found |
|---|---|---|---|---|---|---|
| 42 (default) | 0.919 | 87.2% | 82.1% | 89.7% | 26/26 | 100%, 0 false |
| 7 | 0.957 | 95.5% | 74.4% | 95.0% | 26/26 | 100%, 0 false |
| 13 | 0.955 | 93.3% | 80.6% | 89.5% | 26/26 | 100%, 0 false |
| 21 | 0.934 | 90.0% | 81.2% | 90.1% | 26/26 | 100%, 0 false |
| 99 | 0.930 | 96.6% | 56.4% | 95.1% | 26/26 | 100%, 0 false |

The cost-based threshold trades precision for recall differently per world (seed 99 alerts more aggressively),
which is why precision varies more than PR-AUC. Reproduce with `python run_pipeline.py --seed <n>`.

## Limitations
* All data is synthetic, so these numbers show the method works when the attack patterns are known; they are not
  estimates of performance on a real bank's or company's data.
* The threat rules were written with knowledge of the injected attack types, so 26/26 detection is an upper bound;
  the Isolation Forest layer is the part meant for unknown behaviour.

## Why synthetic data?
Real fraud and intrusion data is confidential and rarely labelled. Generating data with **known, injected attacks**
makes every detector measurable (recall per attack type, precision per rule) and keeps the project safe to publish.
The generator deliberately adds realistic noise so the problem isn't trivially easy: legitimate travel, new phones,
night-time shopping, big one-off purchases, and attackers using domestic VPNs. The modules take plain pandas
DataFrames, so they can be pointed at real data (e.g. the Kaggle credit-card fraud set, Windows/Okta auth logs, CICIDS)
by mapping the columns.

## Next steps
* Stream scoring (Kafka / Spark Structured Streaming) and MLflow model registry + drift monitoring
* SHAP explanations per alert; analyst feedback loop to retrain on confirmed cases
* Export alerts as Sigma rules / to a SIEM (Splunk, Elastic, Sentinel)
* Graph features (shared devices/IPs across accounts) to catch fraud rings

---

*Built by Rahul Reddy Putta: Data Scientist (M.S. Data Science, University of West Florida).*

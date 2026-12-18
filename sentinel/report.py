"""Builds a single-file HTML security dashboard from the pipeline results."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go

C = {"bg": "#0b1220", "panel": "#111a2e", "line": "#1f2a44", "ink": "#e6ebf5", "muted": "#8a96b0",
     "blue": "#4c8dff", "teal": "#2ec4b6", "amber": "#f4a259", "red": "#ef476f", "violet": "#9b7bff"}
SEV_COLOR = {"critical": C["red"], "high": C["amber"], "medium": C["violet"], "low": C["muted"]}
MODEL_COLOR = {"Gradient Boosting": C["teal"], "Isolation Forest": C["violet"], "Rules baseline": C["amber"]}


def _layout(fig, h=340, **kw):
    base = dict(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=50, r=20, t=30, b=45),
                font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=C["ink"], size=12),
                legend=dict(orientation="h", y=1.12, x=0))
    fig.update_layout(**{**base, **kw})
    fig.update_xaxes(gridcolor=C["line"], zeroline=False)
    fig.update_yaxes(gridcolor=C["line"], zeroline=False)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def _table(df: pd.DataFrame, fmt: dict | None = None, badge: str | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            s = fmt[c](v) if c in fmt else str(v)
            cls = ""
            if c == badge:
                cls = f' class="badge {html.escape(str(v)).lower().split()[0]}"'
                cells.append(f"<td><span{cls}>{html.escape(s)}</span></td>")
            else:
                cells.append(f"<td>{html.escape(s)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


pct = lambda v: f"{v:.1%}"
num = lambda v: f"{v:,.0f}"
money = lambda v: f"${v:,.0f}"
f3 = lambda v: f"{v:.3f}"


def build(fraud: dict, threats: dict, integ: dict, meta: dict) -> str:
    gb = fraud["metrics"][0]

    # ---------------- fraud charts ---------------- #
    fig = go.Figure()
    for name, cur in fraud["pr_curves"].items():
        auc = next(m["pr_auc"] for m in fraud["metrics"] if m["model"] == name)
        fig.add_scatter(x=cur["recall"], y=cur["precision"], mode="lines", name=f"{name} (PR-AUC {auc:.2f})",
                        line=dict(color=MODEL_COLOR[name], width=2.5))
    pr_chart = _layout(fig, xaxis_title="Recall (share of fraud caught)", yaxis_title="Precision (alerts that are fraud)",
                       legend=dict(x=0.02, y=0.04, xanchor="left", yanchor="bottom", bgcolor="rgba(11,18,32,.75)"))

    imp = pd.DataFrame(fraud["importance"]).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=C["teal"]))
    imp_chart = _layout(fig, h=340, xaxis_title="Drop in PR-AUC when feature is shuffled")

    rbt = pd.DataFrame(fraud["recall_by_type"])
    fig = go.Figure(go.Bar(x=rbt["fraud_type"].str.replace("_", " "), y=rbt["recall"], marker_color=C["blue"],
                           text=[f"{r:.0%}<br>({s}/{c})" for r, s, c in zip(rbt["recall"], rbt["sum"], rbt["count"])],
                           textposition="outside"))
    type_chart = _layout(fig, h=300, yaxis=dict(range=[0, 1.18], tickformat=".0%", title="Recall"))

    model_tbl = pd.DataFrame(fraud["metrics"])[["model", "pr_auc", "roc_auc", "precision", "recall", "alerts",
                                                "recall_at_1pct_budget", "fraud_dollars_caught_pct", "net_savings"]]
    model_tbl.columns = ["Model", "PR-AUC", "ROC-AUC", "Precision", "Recall", "Alerts", "Recall @1% budget",
                         "Fraud $ caught", "Net savings"]
    top = fraud["top_alerts"].head(10).copy()
    top["timestamp"] = top["timestamp"].dt.strftime("%b %d %H:%M")
    top = top[["txn_id", "user_id", "timestamp", "amount", "merchant_category", "country", "fraud_score", "fraud_type"]]
    top.columns = ["Txn", "Customer", "Time", "Amount", "Merchant", "Country", "Score", "Ground truth"]

    # ---------------- threat charts ---------------- #
    al = threats["alerts"].copy()
    al["technique"] = al["mitre_id"] + " · " + al["mitre_name"].str.split(":").str[-1].str.strip()
    fig = go.Figure()
    for sev in ["critical", "high", "medium"]:
        d = al[al["severity"] == sev]
        if len(d):
            fig.add_scatter(x=d["timestamp"], y=d["technique"], mode="markers", name=sev,
                            marker=dict(color=SEV_COLOR[sev], size=11, line=dict(width=1, color=C["bg"])),
                            text=d["entity"] + "<br>" + d["details"], hovertemplate="%{text}<extra></extra>")
    timeline = _layout(fig, h=360, margin=dict(l=280, r=20, t=30, b=40))

    cov = threats["coverage"].copy()
    cov["attack_type"] = cov["attack_type"].str.replace("_", " ")
    cov.columns = ["Attack type", "Detected", "Injected", "Recall"]
    prec = threats["precision"].copy()
    prec["rule"] = prec["rule"].str.replace("_", " ")
    prec.columns = ["Detection", "True positives", "Alerts", "Precision"]
    risk = threats["risk"].copy()
    risk.columns = ["Entity", "Risk score", "Alerts", "MITRE techniques"]
    sample = (al[al["severity"].isin(["critical", "high"])]
              .sort_values(["severity", "timestamp"])[["alert_id", "timestamp", "severity", "mitre_id", "entity", "details"]]
              .head(14).copy())
    sample["timestamp"] = sample["timestamp"].dt.strftime("%b %d %H:%M")
    sample.columns = ["Alert", "Time", "Severity", "MITRE", "Entity", "Evidence"]

    # ---------------- integrity charts ---------------- #
    bc, bf = integ["benford_clean"], integ["benford_fabricated"]
    digits = list(range(1, 10))
    fig = go.Figure()
    fig.add_bar(x=digits, y=bc["observed"], name=f"Real amounts (MAD {bc['mad']:.4f})", marker_color=C["teal"])
    fig.add_bar(x=digits, y=bf["observed"], name=f"30% fabricated (MAD {bf['mad']:.4f})", marker_color=C["red"])
    fig.add_scatter(x=digits, y=bc["expected"], mode="lines+markers", name="Benford expected",
                    line=dict(color=C["ink"], dash="dot"))
    benford_chart = _layout(fig, h=320, xaxis=dict(title="Leading digit", dtick=1),
                            yaxis=dict(title="Share of amounts", tickformat=".0%"), barmode="group")
    findings = integ["findings"].copy()
    findings.columns = ["Record", "Issue", "Detail"]
    q = integ["quality_clean"][["check", "status"]].rename(columns={"status": "Original"})
    q["Tampered"] = integ["quality_tampered"]["status"].values
    q["Violations"] = integ["quality_tampered"]["violations"].values
    q = q.rename(columns={"check": "Control"})

    n_attacks = int(threats["coverage"]["injected"].sum())
    n_found = int(threats["coverage"]["detected"].sum())
    rule_prec = threats["precision"].query("rule != 'ml_anomaly'")
    rule_precision = rule_prec["true_positives"].sum() / rule_prec["alerts"].sum()
    n_truth = sum(len(v) for v in integ["truth"].values())

    kpis = [
        ("Fraud PR-AUC", f"{gb['pr_auc']:.2f}", f"vs {fraud['metrics'][2]['pr_auc']:.2f} for rules"),
        ("Fraud $ caught", pct(gb["fraud_dollars_caught_pct"]), f"{gb['alerts']:,} alerts · {pct(gb['precision'])} precise"),
        ("Attacks detected", f"{n_found}/{n_attacks}", f"from {threats['events']:,} login events"),
        ("Rule precision", pct(rule_precision), f"{len(al)} alerts total"),
        ("Tampering found", f"{round(integ['tamper_detection_rate'] * n_truth)}/{n_truth}",
         f"{integ['false_findings']} false alarms · {integ['records_signed']:,} signed"),
        ("Benford screen", "Flagged", "fabricated amounts detected" if bf["mad"] > 0.015 else "—"),
    ]
    kpi_html = "".join(f'<div class="kpi"><div class="k-label">{html.escape(a)}</div><div class="k-val">{html.escape(b)}</div>'
                       f'<div class="k-sub">{html.escape(c)}</div></div>' for a, b, c in kpis)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sentinel Security Report</title>
<script src="https://cdn.plot.ly/plotly-2.12.1.min.js"></script>
<style>
:root {{ --bg:{C['bg']}; --panel:{C['panel']}; --line:{C['line']}; --ink:{C['ink']}; --muted:{C['muted']};
        --teal:{C['teal']}; --red:{C['red']}; --amber:{C['amber']}; --violet:{C['violet']}; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.55 Inter,-apple-system,"Segoe UI",sans-serif; }}
.wrap {{ max-width:1240px; margin:0 auto; padding:28px 20px 60px; }}
header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:22px; }}
h1 {{ margin:0; font-size:26px; letter-spacing:-.01em; }} h1 span {{ color:var(--teal); }}
.sub {{ color:var(--muted); }}
h2 {{ font-size:18px; margin:40px 0 4px; }} h2 small {{ color:var(--muted); font-weight:400; font-size:13px; margin-left:8px; }}
.lead {{ color:var(--muted); margin:0 0 14px; max-width:900px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }}
.kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
.k-label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
.k-val {{ font-size:28px; font-weight:700; margin:2px 0; color:var(--teal); }}
.k-sub {{ color:var(--muted); font-size:12px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px 16px; min-width:0; }}
.card h3 {{ margin:0 0 6px; font-size:14px; }} .card p {{ color:var(--muted); margin:0 0 6px; font-size:13px; }}
.full {{ grid-column:1/-1; }}
.tbl {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th {{ text-align:left; color:var(--muted); font-weight:500; border-bottom:1px solid var(--line); padding:7px 8px; white-space:nowrap; }}
td {{ border-bottom:1px solid var(--line); padding:7px 8px; vertical-align:top; }}
tr:last-child td {{ border-bottom:none; }}
.badge {{ padding:2px 8px; border-radius:99px; font-size:12px; font-weight:600; }}
.badge.critical, .badge.fail {{ background:rgba(239,71,111,.15); color:var(--red); }}
.badge.high {{ background:rgba(244,162,89,.15); color:var(--amber); }}
.badge.medium {{ background:rgba(155,123,255,.15); color:var(--violet); }}
.badge.pass {{ background:rgba(46,196,182,.15); color:var(--teal); }}
footer {{ color:var(--muted); font-size:12px; margin-top:40px; border-top:1px solid var(--line); padding-top:14px; }}
@media (max-width:860px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style></head>
<body><div class="wrap">
<header><div><h1><span>◆</span> Sentinel Security Report</h1>
<div class="sub">Fraud detection · Cyber-threat detection · Data-integrity assurance</div></div>
<div class="sub">Generated {datetime.now():%b %d, %Y %H:%M} · seed {meta['seed']}</div></header>

<div class="kpis">{kpi_html}</div>

<h2>1 · Fraudulent transactions <small>{meta['transactions']:,} card transactions · {meta['customers']:,} customers</small></h2>
<p class="lead">Behavioural features are computed only from each customer's past (no look-ahead). Models are trained on the
first {fraud['split']['train_rows']:,} transactions and scored on the following {fraud['split']['test_rows']:,}
({fraud['split']['test_fraud']} fraud). The alert threshold minimises missed-fraud dollars plus a $5 analyst review cost.
Best gradient-boosting parameters: {html.escape(str(fraud['best_params']))}.</p>
<div class="grid">
  <div class="card"><h3>Precision–recall on unseen future data</h3><p>Fraud is ~1% of traffic, so PR-AUC is the honest metric.</p>{pr_chart}</div>
  <div class="card"><h3>What drives the model</h3><p>Permutation importance on the test set.</p>{imp_chart}</div>
  <div class="card full"><h3>Model comparison</h3>{_table(model_tbl, {"PR-AUC": f3, "ROC-AUC": f3, "Precision": pct, "Recall": pct,
      "Alerts": num, "Recall @1% budget": pct, "Fraud $ caught": pct, "Net savings": money})}</div>
  <div class="card"><h3>Recall by fraud pattern</h3><p>Stolen cards used in-store look most like normal spending.</p>{type_chart}</div>
  <div class="card"><h3>Highest-risk transactions</h3>{_table(top, {"Amount": lambda v: f"${v:,.2f}", "Score": f3})}</div>
</div>

<h2>2 · Cyber threats in authentication logs <small>{threats['events']:,} login / session events</small></h2>
<p class="lead">Explainable detections mapped to MITRE ATT&amp;CK, plus an Isolation Forest hunting layer for behaviour
no rule describes. Every alert links back to the exact events that triggered it.</p>
<div class="grid">
  <div class="card full"><h3>Alert timeline by ATT&amp;CK technique</h3>{timeline}</div>
  <div class="card"><h3>Detection coverage (injected attacks)</h3>{_table(cov, {"Recall": pct})}</div>
  <div class="card"><h3>Alert precision by detection</h3><p>Rules are precise; the ML layer is a wider threat-hunting queue.</p>{_table(prec, {"Precision": pct})}</div>
  <div class="card full"><h3>Critical &amp; high alerts</h3>{_table(sample, badge="Severity")}</div>
  <div class="card full"><h3>Riskiest entities</h3><p>Severity-weighted score (critical 10 · high 6 · medium 3).</p>{_table(risk)}</div>
</div>

<h2>3 · Data integrity &amp; manipulation <small>{integ['records_signed']:,} records under HMAC-SHA256 hash chain</small></h2>
<p class="lead">A simulated insider shrank 6 transaction amounts, deleted 3 records and inserted 2 forged rows.
The signed ledger pinpoints each change; data-quality controls and a Benford's-law screen add independent evidence.</p>
<div class="grid">
  <div class="card"><h3>Ledger verification findings</h3><p>Original data verified with {integ['clean_findings']} findings; tampered copy below.</p>{_table(findings)}</div>
  <div class="card"><h3>Data-quality controls</h3><p>Reconciliation-style checks before data is trusted downstream.</p>{_table(q, badge="Tampered")}</div>
  <div class="card full"><h3>Benford's-law first-digit test</h3><p>Real amounts: {html.escape(bc['verdict'])}.
  With 30% invented figures: {html.escape(bf['verdict'])}. (MAD thresholds per Nigrini; chi-square is over-sensitive at this sample size.)</p>{benford_chart}</div>
</div>

<footer>Sentinel v1.0 · synthetic data with labelled, injected attacks so every detector can be measured ·
Python · pandas · scikit-learn · SciPy · Plotly</footer>
</div></body></html>"""

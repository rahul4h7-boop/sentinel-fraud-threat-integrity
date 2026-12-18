"""Run the full Sentinel pipeline: generate data → detect fraud → detect threats → verify integrity → report.

    python run_pipeline.py            # default run (seed 42)
    python run_pipeline.py --seed 7   # different synthetic world
    python run_pipeline.py --save-data
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sentinel import fraud, integrity, report, threats
from sentinel.data_gen import generate_auth_logs, generate_transactions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--save-data", action="store_true", help="also write the raw synthetic datasets to data/")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    step = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    step("Generating synthetic transactions and auth logs …")
    tx, users = generate_transactions(seed=args.seed)
    logs = generate_auth_logs(seed=args.seed + 1)
    if args.save_data:
        Path("data").mkdir(exist_ok=True)
        tx.to_csv("data/transactions.csv", index=False)
        logs.to_csv("data/auth_logs.csv", index=False)

    step(f"Fraud detection on {len(tx):,} transactions (tuning gradient boosting) …")
    fr = fraud.run(tx, users, seed=args.seed)
    step(f"Threat detection on {len(logs):,} auth events …")
    th = threats.run(logs)
    step("Integrity: signing ledger, simulating tampering, quality + Benford checks …")
    ig = integrity.run(tx)

    step("Writing outputs …")
    fr["top_alerts"].to_csv(out / "fraud_alerts.csv", index=False)
    th["alerts"].to_csv(out / "threat_alerts.csv", index=False)
    ig["findings"].to_csv(out / "integrity_findings.csv", index=False)
    meta = {"seed": args.seed, "transactions": len(tx), "customers": len(users)}
    (out / "report.html").write_text(report.build(fr, th, ig, meta), encoding="utf-8")

    metrics = {
        "fraud": {"models": fr["metrics"], "best_params": fr["best_params"], "split": fr["split"],
                  "recall_by_type": fr["recall_by_type"]},
        "threats": {"coverage": th["coverage"].to_dict("records"), "precision": th["precision"].to_dict("records"),
                    "alerts": int(len(th["alerts"]))},
        "integrity": {"records_signed": ig["records_signed"], "tamper_detection_rate": ig["tamper_detection_rate"],
                      "false_findings": ig["false_findings"], "benford_clean_mad": ig["benford_clean"]["mad"],
                      "benford_fabricated_mad": ig["benford_fabricated"]["mad"]},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    gb = fr["metrics"][0]
    cov = th["coverage"]
    step("Done.\n")
    print(f"  Fraud      PR-AUC {gb['pr_auc']:.3f} | recall {gb['recall']:.1%} | precision {gb['precision']:.1%} "
          f"| fraud $ caught {gb['fraud_dollars_caught_pct']:.1%}")
    print(f"  Threats    {cov['detected'].sum()}/{cov['injected'].sum()} injected attacks detected | "
          f"{len(th['alerts'])} alerts")
    print(f"  Integrity  {ig['tamper_detection_rate']:.0%} of tampering found | {ig['false_findings']} false findings | "
          f"Benford MAD clean {ig['benford_clean']['mad']:.4f} vs fabricated {ig['benford_fabricated']['mad']:.4f}")
    print(f"\n  Report → {out / 'report.html'}")


if __name__ == "__main__":
    main()

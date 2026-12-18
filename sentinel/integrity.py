"""Data-integrity & manipulation detection.

Three complementary controls:
  1. Tamper-evident ledger — every record is chained to the previous one with HMAC-SHA256
     (like a lightweight blockchain / audit log). Any edit, deletion or insertion is pinpointed.
     Using an HMAC key means an attacker who can rewrite the data still can't forge the chain.
  2. Data-quality controls — duplicate ids, nulls, impossible values, future timestamps,
     ordering breaks (the reconciliation checks a finance or claims team runs before reporting).
  3. Benford's-law screening — naturally occurring amounts follow Benford's first-digit
     distribution; fabricated or manipulated figures usually don't (a classic forensic-accounting test).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

GENESIS = "0" * 64


def _key() -> bytes:
    # In production this comes from a secrets manager / KMS, never from source control.
    return os.environ.get("SENTINEL_LEDGER_KEY", "demo-only-key-change-me").encode()


def _canonical(rec: dict) -> bytes:
    return json.dumps(rec, sort_keys=True, default=str, separators=(",", ":")).encode()


def _sign(prev_hash: str, rec: dict, key: bytes) -> str:
    return hmac.new(key, prev_hash.encode() + _canonical(rec), hashlib.sha256).hexdigest()


def build_ledger(df: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, str]:
    """Return (ledger, head_hash). Publish/store the head hash separately (e.g. WORM storage)."""
    key, prev, out = _key(), GENESIS, []
    for rec in df.to_dict("records"):
        h = _sign(prev, rec, key)
        out.append((rec[id_col], prev, h))
        prev = h
    return pd.DataFrame(out, columns=[id_col, "prev_hash", "hash"]), prev


def verify_ledger(df: pd.DataFrame, ledger: pd.DataFrame, head_hash: str, id_col: str) -> pd.DataFrame:
    """Compare current data with the ledger; return one finding per tampered record."""
    key = _key()
    findings = []
    # the ledger itself must be an unbroken chain ending at the trusted head hash
    chain_ok = (ledger["prev_hash"].iloc[1:].values == ledger["hash"].iloc[:-1].values).all() \
        and ledger["prev_hash"].iloc[0] == GENESIS and ledger["hash"].iloc[-1] == head_hash
    if not chain_ok:
        findings.append({id_col: "—", "issue": "ledger_chain_broken", "detail": "ledger was altered"})

    led = ledger.set_index(id_col)
    seen = set()
    for rec in df.to_dict("records"):
        rid = rec[id_col]
        if rid in seen:
            findings.append({id_col: rid, "issue": "duplicated", "detail": "record id appears more than once"})
            continue
        seen.add(rid)
        if rid not in led.index:
            findings.append({id_col: rid, "issue": "inserted", "detail": "record not in signed ledger"})
        elif not hmac.compare_digest(_sign(led.at[rid, "prev_hash"], rec, key), led.at[rid, "hash"]):
            findings.append({id_col: rid, "issue": "modified", "detail": "content does not match signature"})
    for rid in led.index.difference(list(seen)):
        findings.append({id_col: rid, "issue": "deleted", "detail": "signed record is missing"})
    return pd.DataFrame(findings, columns=[id_col, "issue", "detail"])


def tamper(df: pd.DataFrame, id_col: str = "txn_id", seed: int = 1) -> tuple[pd.DataFrame, dict]:
    """Simulate an insider covering their tracks. Returns (tampered_df, ground_truth)."""
    rng = np.random.default_rng(seed)
    t = df.copy()
    mod = rng.choice(len(t), 6, replace=False)
    t.loc[t.index[mod], "amount"] = (t.loc[t.index[mod], "amount"] * 0.1).round(2)  # shrink amounts
    rest = np.setdiff1d(np.arange(len(t)), mod)
    dele = rng.choice(rest, 3, replace=False)
    deleted_ids = t.iloc[dele][id_col].tolist()
    t = t.drop(t.index[dele])
    fake = t.iloc[[10, 20]].copy()
    fake[id_col] = ["T9999998", t.iloc[30][id_col]]          # one forged id, one duplicate id
    fake["amount"] = [-250.00, 999.99]                         # one impossible negative amount
    t = pd.concat([t, fake], ignore_index=True)
    truth = {"modified": df.iloc[mod][id_col].tolist(), "deleted": deleted_ids,
             "inserted": ["T9999998"], "duplicated": [t.iloc[30][id_col]]}
    return t, truth


def quality_checks(df: pd.DataFrame, id_col: str = "txn_id", ts_col: str = "timestamp",
                   now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now()
    checks = [
        ("Unique record ids", int(df[id_col].duplicated().sum())),
        ("No missing values", int(df.isna().any(axis=1).sum())),
        ("Amounts are positive", int((df["amount"] <= 0).sum())),
        ("No future timestamps", int((df[ts_col] > now).sum())),
        ("Ids follow time order", int((df.sort_values(id_col)[ts_col].diff().dt.total_seconds() < 0).sum())),
        ("Valid coordinates", int((~df["lat"].between(-90, 90) | ~df["lon"].between(-180, 180)).sum())),
    ]
    return pd.DataFrame([{"check": c, "violations": v, "status": "PASS" if v == 0 else "FAIL"} for c, v in checks])


BENFORD = np.log10(1 + 1 / np.arange(1, 10))


def benford(amounts: pd.Series) -> dict:
    """First-digit test. MAD thresholds follow Nigrini (2012) for first digits."""
    a = amounts[amounts >= 1].astype(float)
    first = (a / 10 ** np.floor(np.log10(a))).astype(int).clip(1, 9)
    observed = np.bincount(first, minlength=10)[1:] / len(first)
    mad = float(np.mean(np.abs(observed - BENFORD)))
    chi2, p = stats.chisquare(observed * len(first), BENFORD * len(first))
    verdict = ("close conformity" if mad < 0.006 else "acceptable conformity" if mad < 0.012
               else "marginal conformity" if mad < 0.015 else "NONCONFORMITY — investigate")
    return {"observed": observed.tolist(), "expected": BENFORD.tolist(), "mad": mad,
            "chi2": float(chi2), "p_value": float(p), "n": int(len(first)), "verdict": verdict}


def fabricate_amounts(amounts: pd.Series, share: float = 0.3, seed: int = 2) -> pd.Series:
    """Replace a share of amounts with 'made-up' human-style numbers for the Benford demo."""
    rng = np.random.default_rng(seed)
    out = amounts.copy()
    idx = rng.choice(len(out), int(len(out) * share), replace=False)
    out.iloc[idx] = rng.integers(30, 99, len(idx)) * 10 ** rng.integers(0, 3, len(idx)) + rng.choice([0, 0.99], len(idx))
    return out


def run(tx: pd.DataFrame, sample: int = 20000) -> dict:
    base = tx.drop(columns=["is_fraud", "fraud_type"]).head(sample).reset_index(drop=True)
    ledger, head = build_ledger(base, "txn_id")
    clean_findings = verify_ledger(base, ledger, head, "txn_id")
    tampered, truth = tamper(base)
    findings = verify_ledger(tampered, ledger, head, "txn_id")
    expected = {(i, k) for k, ids in truth.items() for i in ids}
    found = set(zip(findings["txn_id"], findings["issue"]))
    return {
        "records_signed": int(len(base)), "head_hash": head,
        "clean_findings": int(len(clean_findings)),
        "findings": findings, "truth": truth,
        "tamper_detection_rate": len(expected & found) / len(expected),
        "false_findings": len(found - expected),
        "quality_clean": quality_checks(base),
        "quality_tampered": quality_checks(tampered),
        "benford_clean": benford(tx["amount"]),
        "benford_fabricated": benford(fabricate_amounts(tx["amount"])),
    }

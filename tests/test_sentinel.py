import numpy as np
import pandas as pd
import pytest

from sentinel import integrity, threats
from sentinel.data_gen import generate_auth_logs, generate_transactions
from sentinel.fraud import build_features


@pytest.fixture(scope="module")
def tx_small():
    return generate_transactions(n_users=150, days=20, fraud_events=25, seed=3)


@pytest.fixture(scope="module")
def logs_small():
    return generate_auth_logs(n_users=120, days=14, seed=11)


# ---------------- fraud features ---------------- #
def test_features_have_no_lookahead(tx_small):
    """Changing a *future* transaction must not change features of earlier ones."""
    tx, users = tx_small
    base = build_features(tx, users).set_index("txn_id")
    last = tx.groupby("user_id")["timestamp"].idxmax().iloc[0]
    tx2 = tx.copy()
    tx2.loc[last, "amount"] *= 100
    changed = build_features(tx2, users).set_index("txn_id")
    earlier = tx[(tx["user_id"] == tx.loc[last, "user_id"]) & (tx.index != last)]["txn_id"]
    cols = ["amount_z_user", "txn_count_24h", "secs_since_last", "is_new_device"]
    pd.testing.assert_frame_equal(base.loc[earlier, cols], changed.loc[earlier, cols])


def test_first_transaction_is_not_new_device(tx_small):
    f = build_features(*tx_small)
    first = f.sort_values("timestamp").groupby("user_id").head(1)
    assert (first["is_new_device"] == 0).all()


# ---------------- threat detections ---------------- #
def _event(eid, ts, user="alice", ip="1.1.1.1", success=True, lat=40.7, lon=-74.0, mb=20.0, priv=False):
    return dict(event_id=eid, timestamp=pd.Timestamp(ts), user=user, src_ip=ip, country="US", lat=lat, lon=lon,
                success=success, mb_out=mb, privileged=priv, attack_type="benign", attack_id="")


def test_brute_force_fires_and_escalates_on_success():
    ev = [_event(i, f"2026-08-03 10:00:{i:02d}", ip="6.6.6.6", success=False, mb=0) for i in range(15)]
    ev.append(_event(99, "2026-08-03 10:01:00", ip="6.6.6.6", success=True))
    alerts = threats.detect_brute_force(pd.DataFrame(ev))
    assert len(alerts) == 1 and alerts[0]["severity"] == "critical"
    assert alerts[0]["mitre_id"] == "T1110.001"


def test_few_failures_do_not_fire():
    ev = [_event(i, f"2026-08-03 10:0{i}:00", success=False, mb=0) for i in range(4)]
    assert threats.detect_brute_force(pd.DataFrame(ev)) == []


def test_impossible_travel_flags_away_not_return():
    ev = [_event(i, f"2026-08-0{i + 1} 09:00") for i in range(5)]                      # home: New York
    ev.append(_event(10, "2026-08-06 09:00"))
    ev.append(_event(11, "2026-08-06 09:40", lat=55.76, lon=37.62, ip="9.9.9.9"))     # Moscow 40 min later
    ev.append(_event(12, "2026-08-06 13:00"))                                          # back home
    alerts = threats.detect_impossible_travel(pd.DataFrame(ev))
    assert [a["event_ids"] for a in alerts] == [[11]]


def test_injected_attacks_are_all_detected(logs_small):
    r = threats.run(logs_small)
    assert r["coverage"]["recall"].min() == 1.0


# ---------------- integrity ---------------- #
def test_ledger_detects_every_tamper(tx_small):
    tx, _ = tx_small
    base = tx.drop(columns=["is_fraud", "fraud_type"]).head(500).reset_index(drop=True)
    ledger, head = integrity.build_ledger(base, "txn_id")
    assert integrity.verify_ledger(base, ledger, head, "txn_id").empty
    tampered, truth = integrity.tamper(base)
    found = integrity.verify_ledger(tampered, ledger, head, "txn_id")
    for issue, ids in truth.items():
        assert set(ids) <= set(found.loc[found["issue"] == issue, "txn_id"])


def test_forged_ledger_breaks_chain(tx_small):
    tx, _ = tx_small
    base = tx.drop(columns=["is_fraud", "fraud_type"]).head(100).reset_index(drop=True)
    ledger, head = integrity.build_ledger(base, "txn_id")
    ledger.loc[50, "hash"] = "f" * 64
    found = integrity.verify_ledger(base, ledger, head, "txn_id")
    assert "ledger_chain_broken" in set(found["issue"])


def test_benford_separates_real_from_fabricated():
    rng = np.random.default_rng(0)
    real = pd.Series(rng.lognormal(4, 1.5, 20000))
    assert integrity.benford(real)["mad"] < 0.012
    assert integrity.benford(integrity.fabricate_amounts(real))["mad"] > 0.015

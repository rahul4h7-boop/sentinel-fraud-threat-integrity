"""Cyber-threat detection on authentication / session logs.

Layer 1 — explainable SOC detections, each mapped to MITRE ATT&CK:
    brute force, password spraying, impossible travel, data exfiltration, off-hours privileged access
Layer 2 — Isolation Forest over per-session behaviour to surface "unknown unknowns".

Every alert carries severity, MITRE technique, the entity involved and the event ids that
triggered it, so analysts can pivot straight to the evidence. Detection quality is measured
against the injected, labelled attacks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .fraud import haversine_km

MITRE = {
    "brute_force": ("T1110.001", "Brute Force: Password Guessing"),
    "password_spray": ("T1110.003", "Brute Force: Password Spraying"),
    "impossible_travel": ("T1078", "Valid Accounts (credential misuse)"),
    "exfiltration": ("T1048", "Exfiltration Over Alternative Protocol"),
    "off_hours_privileged": ("T1078.002", "Valid Accounts: Domain Accounts"),
    "ml_anomaly": ("—", "Anomalous session (Isolation Forest)"),
}
SEVERITY_POINTS = {"critical": 10, "high": 6, "medium": 3, "low": 1}

# Tunable thresholds (documented so analysts can reason about them)
BF_FAILS, BF_WINDOW = 10, pd.Timedelta(minutes=10)
SPRAY_USERS, SPRAY_WINDOW = 15, pd.Timedelta(minutes=30)
TRAVEL_KMH, TRAVEL_MIN_KM = 900, 500
EXFIL_Z = 5.0


def _alert(rule, ts, entity, severity, events, details):
    mid, mname = MITRE[rule]
    return dict(rule=rule, timestamp=ts, entity=entity, severity=severity, mitre_id=mid,
                mitre_name=mname, details=details, event_ids=list(map(int, events)))


def detect_brute_force(logs):
    alerts = []
    fails = logs[~logs["success"]]
    for (ip, user), g in fails.groupby(["src_ip", "user"]):
        if len(g) < BF_FAILS:
            continue
        t = g["timestamp"].values
        counts = np.arange(len(t)) - np.searchsorted(t, t - BF_WINDOW.to_timedelta64()) + 1
        if counts.max() < BF_FAILS:
            continue
        later = logs[(logs["src_ip"] == ip) & (logs["user"] == user) & logs["success"]
                     & (logs["timestamp"] > g["timestamp"].min())
                     & (logs["timestamp"] <= g["timestamp"].max() + pd.Timedelta(minutes=30))]
        compromised = len(later) > 0
        alerts.append(_alert("brute_force", g["timestamp"].min(), f"{user} ← {ip}",
                             "critical" if compromised else "high",
                             list(g["event_id"]) + list(later["event_id"]),
                             f"{len(g)} failed logins (peak {counts.max()} in 10 min)"
                             + ("; followed by a SUCCESSFUL login" if compromised else "")))
    return alerts


def detect_password_spray(logs):
    alerts = []
    fails = logs[~logs["success"]]
    for ip, g in fails.groupby("src_ip"):
        if g["user"].nunique() < SPRAY_USERS:
            continue
        t, users = g["timestamp"].values, g["user"].values
        start = np.searchsorted(t, t - SPRAY_WINDOW.to_timedelta64())
        peak = max(len(set(users[s:i + 1])) for i, s in enumerate(start))
        if peak < SPRAY_USERS:
            continue
        hits = logs[(logs["src_ip"] == ip) & logs["success"]]
        alerts.append(_alert("password_spray", g["timestamp"].min(), ip,
                             "critical" if len(hits) else "high",
                             list(g["event_id"]) + list(hits["event_id"]),
                             f"{g['user'].nunique()} accounts targeted (peak {peak} in 30 min); "
                             f"{len(hits)} succeeded"))
    return alerts


def detect_impossible_travel(logs):
    s = logs[logs["success"]].sort_values(["user", "timestamp"]).copy()
    home = s.groupby("user")[["lat", "lon"]].transform(lambda x: x.mode().iloc[0])
    s["km_from_home"] = haversine_km(home["lat"], home["lon"], s["lat"], s["lon"])
    g = s.groupby("user")
    s["prev_lat"], s["prev_lon"] = g["lat"].shift(), g["lon"].shift()
    s["prev_ts"], s["prev_country"] = g["timestamp"].shift(), g["country"].shift()
    s = s.dropna(subset=["prev_lat"]).copy()
    km = haversine_km(s["prev_lat"], s["prev_lon"], s["lat"], s["lon"])
    hours = ((s["timestamp"] - s["prev_ts"]).dt.total_seconds() / 3600).clip(lower=1 / 60)
    s["km"], s["kmh"] = km, km / hours
    # only flag the jump *away* from the user's usual location — returning home is not suspicious
    hits = s[(s["kmh"] > TRAVEL_KMH) & (s["km"] > TRAVEL_MIN_KM) & (s["km_from_home"] > TRAVEL_MIN_KM)]
    return [_alert("impossible_travel", r.timestamp, r.user, "high", [r.event_id],
                   f"{r.prev_country} → {r.country}: {r.km:,.0f} km in "
                   f"{(r.timestamp - r.prev_ts).total_seconds() / 60:.0f} min ({r.kmh:,.0f} km/h)")
            for r in hits.itertuples()]


def detect_exfiltration(logs):
    s = logs[logs["success"] & (logs["mb_out"] > 0)].copy()
    s["log_mb"] = np.log(s["mb_out"])
    med = s.groupby("user")["log_mb"].transform("median")
    mad = s.groupby("user")["log_mb"].transform(lambda x: (x - x.median()).abs().median())
    s["robust_z"] = 0.6745 * (s["log_mb"] - med) / mad.clip(lower=0.1)
    hits = s[s["robust_z"] > EXFIL_Z]
    return [_alert("exfiltration", r.timestamp, r.user, "critical", [r.event_id],
                   f"{r.mb_out:,.0f} MB sent ({np.exp(r.log_mb - med[r.Index]):.0f}× usual, robust z={r.robust_z:.1f})")
            for r in hits.itertuples()]


def detect_off_hours_privileged(logs):
    s = logs.sort_values("timestamp").copy()
    first_ip = s.groupby(["user", "src_ip"]).cumcount() == 0
    # no history requirement: an admin's *first ever* login at 3am from an unknown IP is still suspicious
    hits = s[s["privileged"] & s["success"] & s["timestamp"].dt.hour.between(0, 5) & first_ip]
    return [_alert("off_hours_privileged", r.timestamp, r.user, "high", [r.event_id],
                   f"admin login at {r.timestamp:%H:%M} from never-seen IP {r.src_ip}")
            for r in hits.itertuples()]


def session_features(logs):
    s = logs.sort_values("timestamp").copy()
    s["hour"] = s["timestamp"].dt.hour + s["timestamp"].dt.minute / 60
    s["log_mb"] = np.log1p(s["mb_out"])
    # baselines come from the user's *successful* sessions only, so an attacker hammering
    # the account with failures can't redefine what "normal" looks like
    ok = s[s["success"]]
    s["new_ip"] = 0
    # an IP only counts as "new" once the user has an established history (warm-up of 10 sessions)
    s.loc[ok.index, "new_ip"] = ((ok.groupby(["user", "src_ip"]).cumcount() == 0)
                                 & (ok.groupby("user").cumcount() >= 10)).astype(int)
    home = ok.groupby("user")[["lat", "lon"]].agg(lambda x: x.mode().iloc[0])
    hl = s["user"].map(home["lat"]).fillna(s["lat"])
    hn = s["user"].map(home["lon"]).fillna(s["lon"])
    s["km_from_usual"] = haversine_km(hl, hn, s["lat"], s["lon"])
    # only unusually *high* outbound data matters (a 0-byte session is not exfiltration)
    med_mb = ok[ok["mb_out"] > 0].groupby("user")["log_mb"].median()
    s["user_mb_ratio"] = (s["log_mb"] - s["user"].map(med_mb).fillna(s["log_mb"])).clip(lower=0)
    # failed logins for this user in the hour before the event
    fails_before = np.zeros(len(s))
    t_all = s["timestamp"].values
    is_fail = (~s["success"]).values
    for _, idx in s.groupby("user").indices.items():
        idx = np.asarray(idx)
        ft = t_all[idx][is_fail[idx]]
        hi = np.searchsorted(ft, t_all[idx], side="left")
        lo = np.searchsorted(ft, t_all[idx] - np.timedelta64(1, "h"), side="left")
        fails_before[idx] = hi - lo
    s["fails_before"] = fails_before
    return s


def detect_ml_anomalies(logs, contamination=0.001, seed=0):
    s = session_features(logs)
    s = s[s["success"]]
    cols = ["hour", "user_mb_ratio", "new_ip", "km_from_usual", "fails_before"]
    X = s[cols].astype(float).values
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed).fit(X)
    s["anomaly_score"] = -iso.score_samples(X)
    hits = s[iso.predict(X) == -1]
    return [_alert("ml_anomaly", r.timestamp, r.user, "medium", [r.event_id],
                   f"score {r.anomaly_score:.2f}: hour {r.hour:.1f}, new IP={r.new_ip}, "
                   f"{r.km_from_usual:,.0f} km from usual, data ×{np.exp(r.user_mb_ratio):.1f}")
            for r in hits.itertuples()]


DETECTORS = [detect_brute_force, detect_password_spray, detect_impossible_travel,
             detect_exfiltration, detect_off_hours_privileged, detect_ml_anomalies]


def evaluate(logs, alerts_df):
    """Per attack type: how many injected attacks were caught, and alert precision per rule."""
    flagged = set(e for ids in alerts_df["event_ids"] for e in ids)
    attacks = logs[logs["attack_type"] != "benign"]
    caught = attacks.assign(hit=attacks["event_id"].isin(flagged)).groupby(["attack_type", "attack_id"])["hit"].any()
    coverage = caught.groupby(level=0).agg(["sum", "count"]).reset_index()
    coverage.columns = ["attack_type", "detected", "injected"]
    coverage["recall"] = coverage["detected"] / coverage["injected"]

    malicious = set(attacks["event_id"])
    a = alerts_df.assign(true_positive=alerts_df["event_ids"].apply(lambda ids: any(i in malicious for i in ids)))
    precision = a.groupby("rule")["true_positive"].agg(["sum", "count"]).reset_index()
    precision.columns = ["rule", "true_positives", "alerts"]
    precision["precision"] = precision["true_positives"] / precision["alerts"]
    return coverage, precision, a


def entity_risk(alerts_df, top=10):
    pts = alerts_df["severity"].map(SEVERITY_POINTS)
    return (alerts_df.assign(points=pts).groupby("entity")
            .agg(risk_score=("points", "sum"), alerts=("rule", "count"),
                 techniques=("mitre_id", lambda x: ", ".join(sorted(set(x)))))
            .sort_values("risk_score", ascending=False).head(top).reset_index())


def run(logs: pd.DataFrame) -> dict:
    alerts = [a for det in DETECTORS for a in det(logs)]
    alerts_df = pd.DataFrame(alerts).sort_values("timestamp").reset_index(drop=True)
    alerts_df.insert(0, "alert_id", [f"A{i:04d}" for i in range(len(alerts_df))])
    coverage, precision, alerts_df = evaluate(logs, alerts_df)
    return {"alerts": alerts_df, "coverage": coverage, "precision": precision,
            "risk": entity_risk(alerts_df), "events": int(len(logs))}

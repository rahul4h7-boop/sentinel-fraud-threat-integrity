"""Synthetic, labelled security datasets.

Real fraud and intrusion data is sensitive and rarely labelled, so Sentinel generates
realistic data with *known* injected attacks. That makes every detector measurable
(precision / recall per attack type) and the project safe to publish.

Two datasets:
  * card transactions with injected fraud (account takeover, card testing, stolen card)
  * authentication / session logs with injected attacks (brute force, password spraying,
    impossible travel, data exfiltration, off-hours privileged access)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOME_CITIES = [
    ("New York", "US", 40.71, -74.01), ("Chicago", "US", 41.88, -87.63),
    ("Miami", "US", 25.76, -80.19), ("Dallas", "US", 32.78, -96.80),
    ("Seattle", "US", 47.61, -122.33), ("Pensacola", "US", 30.42, -87.22),
    ("Atlanta", "US", 33.75, -84.39), ("Denver", "US", 39.74, -104.99),
]
TRAVEL_CITIES = [("Toronto", "CA", 43.65, -79.38), ("London", "GB", 51.51, -0.13),
                 ("Cancun", "MX", 21.16, -86.85)]
ATTACKER_CITIES = [
    ("Lagos", "NG", 6.52, 3.38), ("Moscow", "RU", 55.76, 37.62),
    ("Sao Paulo", "BR", -23.55, -46.63), ("Manila", "PH", 14.60, 120.98),
    ("Bucharest", "RO", 44.43, 26.10), ("Shenzhen", "CN", 22.54, 114.06),
]
NORMAL_MCC = ["grocery", "restaurant", "gas", "retail", "travel",
              "online_retail", "utilities", "entertainment"]
HIGH_RISK_MCC = ["electronics", "gift_cards", "crypto_exchange", "wire_transfer"]
START = pd.Timestamp("2026-08-01")


def _ip(rng: np.random.Generator) -> str:
    return ".".join(str(x) for x in rng.integers(1, 255, size=4))


# --------------------------------------------------------------------------- #
# Transactions
# --------------------------------------------------------------------------- #
def generate_transactions(n_users: int = 2000, days: int = 60, fraud_events: int = 260,
                          seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (transactions, users). Transactions carry `is_fraud` and `fraud_type` labels."""
    rng = np.random.default_rng(seed)
    users, rows = [], []

    for u in range(n_users):
        uid = f"U{u:05d}"
        city = HOME_CITIES[rng.integers(len(HOME_CITIES))]
        base = rng.lognormal(3.4, 0.7)                     # typical spend ($)
        rate = rng.gamma(2.0, 0.6)                         # txns per day
        peak = rng.normal(15, 3)                           # favourite hour
        prefs = rng.dirichlet(np.ones(len(NORMAL_MCC)) * 0.7)
        devices = [f"D{u:05d}_{k}" for k in range(rng.integers(1, 3))]
        users.append(dict(user_id=uid, home_city=city[0], home_country=city[1],
                          home_lat=city[2], home_lon=city[3], base_amount=base))

        n = rng.poisson(rate * days)
        if n == 0:
            continue
        day = rng.uniform(0, days, n).astype(int)
        hour = rng.normal(peak, 3.2, n)
        out = (hour < 6) | (hour > 23.9)
        hour[out] = rng.uniform(6, 23.9, out.sum())
        mcc = rng.choice(NORMAL_MCC, n, p=prefs)
        risky = rng.random(n) < 0.04                       # legit people buy electronics / gift cards too
        mcc[risky] = rng.choice(HIGH_RISK_MCC, risky.sum(), p=[0.55, 0.3, 0.1, 0.05])
        amount = np.round(rng.lognormal(np.log(base), 0.8, n), 2)
        big = rng.random(n) < 0.02                         # occasional big legit purchase (TV, flights)
        amount[big] *= rng.uniform(4, 12, big.sum())
        night = rng.random(n) < 0.015                      # night owls / late online shopping
        hour[night] = rng.uniform(0, 5.5, night.sum())
        ts = START + pd.to_timedelta(day, "D") + pd.to_timedelta(hour * 3600, "s")
        travel = rng.random(n) < 0.03                      # legitimate travel
        new_dev = rng.random(n) < 0.015                    # legitimate new phone / laptop
        for i in range(n):
            c = TRAVEL_CITIES[rng.integers(len(TRAVEL_CITIES))] if travel[i] else city
            if travel[i] and rng.random() < 0.15:          # some travel to the same places attackers sit
                c = ATTACKER_CITIES[rng.integers(len(ATTACKER_CITIES))]
            amt = amount[i] * (4 if travel[i] and mcc[i] == "travel" else 1)
            online = mcc[i] in ("online_retail", "gift_cards", "crypto_exchange") or rng.random() < 0.2
            device = (f"D{u:05d}_new{i}" if new_dev[i] else devices[rng.integers(len(devices))]) \
                if online else "POS_TERMINAL"            # in-store purchases have no customer device
            rows.append(dict(
                user_id=uid, timestamp=ts[i], amount=round(float(amt), 2), merchant_category=mcc[i],
                channel="online" if online else "card_present",
                country=c[1], lat=c[2] + rng.normal(0, 0.05), lon=c[3] + rng.normal(0, 0.05),
                device_id=device, is_fraud=0, fraud_type="legit",
            ))

    users_df = pd.DataFrame(users)
    # ----- inject fraud -------------------------------------------------- #
    victims = users_df.sample(fraud_events, replace=True, random_state=seed)
    for k, v in enumerate(victims.itertuples()):
        kind = rng.choice(["account_takeover", "card_testing", "stolen_card"], p=[0.4, 0.35, 0.25])
        t0 = START + pd.Timedelta(days=float(rng.uniform(1, days - 1)))
        dev = f"FRAUD_DEV_{k}"
        jitter = lambda: (float(rng.normal(0, 0.05)), float(rng.normal(0, 0.05)))
        if kind == "account_takeover":
            # 40% of attackers route through a domestic VPN, so location alone won't catch them
            c = ATTACKER_CITIES[rng.integers(len(ATTACKER_CITIES))] if rng.random() < 0.6 else \
                (v.home_city, v.home_country, v.home_lat, v.home_lon)
            for j in range(rng.integers(2, 7)):
                dl, dn = jitter()
                rows.append(dict(user_id=v.user_id, timestamp=t0 + pd.Timedelta(minutes=float(rng.uniform(0, 180))),
                                 amount=round(float(rng.lognormal(np.log(v.base_amount * 4), 0.7)), 2),
                                 merchant_category=rng.choice(HIGH_RISK_MCC + ["online_retail", "travel"]),
                                 channel="online", country=c[1], lat=c[2] + dl, lon=c[3] + dn, device_id=dev,
                                 is_fraud=1, fraud_type=kind))
        elif kind == "card_testing":
            n_small = rng.integers(4, 14)
            for j in range(n_small):
                dl, dn = jitter()
                rows.append(dict(user_id=v.user_id, timestamp=t0 + pd.Timedelta(minutes=float(j * rng.uniform(0.5, 4))),
                                 amount=round(float(rng.uniform(0.5, 9)), 2), merchant_category="online_retail",
                                 channel="online", country=v.home_country, lat=v.home_lat + dl, lon=v.home_lon + dn,
                                 device_id=dev, is_fraud=1, fraud_type=kind))
            dl, dn = jitter()
            rows.append(dict(user_id=v.user_id, timestamp=t0 + pd.Timedelta(minutes=float(rng.uniform(30, 300))),
                             amount=round(float(rng.uniform(150, 1200)), 2),
                             merchant_category=rng.choice(["electronics", "online_retail", "gift_cards"]),
                             channel="online", country=v.home_country, lat=v.home_lat + dl, lon=v.home_lon + dn,
                             device_id=dev, is_fraud=1, fraud_type=kind))
        else:  # stolen physical card used locally — the subtle one
            t_night = t0.normalize() + pd.Timedelta(hours=float(rng.choice([rng.uniform(0, 5), rng.uniform(17, 23)])))
            for j in range(rng.integers(1, 4)):
                rows.append(dict(user_id=v.user_id, timestamp=t_night + pd.Timedelta(minutes=float(j * 25)),
                                 amount=round(float(v.base_amount * rng.uniform(2.5, 12)), 2),
                                 merchant_category=rng.choice(["electronics", "retail", "gift_cards", "grocery"]),
                                 channel="card_present", country=v.home_country,
                                 lat=v.home_lat + rng.normal(0, 0.05), lon=v.home_lon + rng.normal(0, 0.05),
                                 device_id="POS_TERMINAL", is_fraud=1, fraud_type=kind))

    tx = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(tx))])
    tx["lat"] = tx["lat"].round(4)
    tx["lon"] = tx["lon"].round(4)
    return tx, users_df


# --------------------------------------------------------------------------- #
# Authentication / session logs
# --------------------------------------------------------------------------- #
def generate_auth_logs(n_users: int = 500, days: int = 30, seed: int = 7) -> pd.DataFrame:
    """Return login/session events with `attack_type` and `attack_id` labels."""
    rng = np.random.default_rng(seed)
    rows = []
    profiles = []
    for u in range(n_users):
        user = f"user{u:04d}"
        city = HOME_CITIES[rng.integers(len(HOME_CITIES))]
        ips = [_ip(rng) for _ in range(rng.integers(1, 3))]
        priv = rng.random() < 0.06
        mb = rng.lognormal(np.log(25), 0.4)
        profiles.append((user, city, ips, priv, mb))
        for d in range(days):
            day = START + pd.Timedelta(days=d)
            if day.dayofweek >= 5 and rng.random() < 0.8:
                continue
            for _ in range(rng.integers(1, 4)):
                t = day + pd.Timedelta(hours=float(np.clip(rng.normal(12.5, 2.6), 7, 19.5)))
                ip = ips[rng.integers(len(ips))]
                base = dict(user=user, src_ip=ip, country=city[1], lat=city[2], lon=city[3],
                            privileged=priv, attack_type="benign", attack_id="")
                if rng.random() < 0.05:  # fat-fingered password
                    rows.append({**base, "timestamp": t - pd.Timedelta(seconds=20), "success": False, "mb_out": 0.0})
                rows.append({**base, "timestamp": t, "success": True,
                             "mb_out": round(float(rng.lognormal(np.log(mb), 0.5)), 2)})

    def attack_rows(kind, aid, events):
        for e in events:
            rows.append({"attack_type": kind, "attack_id": aid, "mb_out": 0.0, **e})

    def rand_time():
        return START + pd.Timedelta(days=float(rng.uniform(1, days - 1)))

    for k in range(6):  # brute force against one account
        user, city, *_ = profiles[rng.integers(n_users)]
        c = ATTACKER_CITIES[rng.integers(len(ATTACKER_CITIES))]
        ip, t0, n = _ip(rng), rand_time(), int(rng.integers(30, 150))
        ev = [dict(user=user, src_ip=ip, country=c[1], lat=c[2], lon=c[3], privileged=False,
                   timestamp=t0 + pd.Timedelta(seconds=float(i * rng.uniform(2, 6))), success=False) for i in range(n)]
        if rng.random() < 0.5:
            ev.append({**ev[-1], "timestamp": ev[-1]["timestamp"] + pd.Timedelta(seconds=5), "success": True})
        attack_rows("brute_force", f"BF{k}", ev)

    for k in range(3):  # password spraying: one password, many accounts
        c = ATTACKER_CITIES[rng.integers(len(ATTACKER_CITIES))]
        ip, t0 = _ip(rng), rand_time()
        targets = rng.choice(n_users, 80, replace=False)
        ev = [dict(user=profiles[i][0], src_ip=ip, country=c[1], lat=c[2], lon=c[3], privileged=profiles[i][3],
                   timestamp=t0 + pd.Timedelta(seconds=float(j * rng.uniform(10, 30))), success=rng.random() < 0.02)
              for j, i in enumerate(targets)]
        attack_rows("password_spray", f"PS{k}", ev)

    for k in range(8):  # impossible travel: stolen session/credentials used abroad
        user, city, ips, priv, mb = profiles[rng.integers(n_users)]
        c = ATTACKER_CITIES[rng.integers(len(ATTACKER_CITIES))]
        t0 = rand_time().normalize() + pd.Timedelta(hours=float(rng.uniform(9, 16)))
        rows.append(dict(user=user, src_ip=ips[0], country=city[1], lat=city[2], lon=city[3], privileged=priv,
                         timestamp=t0, success=True, mb_out=round(mb, 2), attack_type="benign", attack_id=""))
        attack_rows("impossible_travel", f"IT{k}", [dict(
            user=user, src_ip=_ip(rng), country=c[1], lat=c[2], lon=c[3], privileged=priv,
            timestamp=t0 + pd.Timedelta(minutes=float(rng.uniform(30, 90))), success=True)])

    for k in range(5):  # insider data exfiltration at night from a known IP
        user, city, ips, priv, mb = profiles[rng.integers(n_users)]
        t0 = rand_time().normalize() + pd.Timedelta(hours=float(rng.uniform(0, 4)))
        ev = [dict(user=user, src_ip=ips[0], country=city[1], lat=city[2], lon=city[3], privileged=priv,
                   timestamp=t0, success=True)]
        attack_rows("exfiltration", f"EX{k}", ev)
        rows[-1]["mb_out"] = round(float(mb * rng.uniform(40, 120)), 2)

    admins = [p for p in profiles if p[3]]
    for k in range(4):  # privileged account used at 2–4am from a brand-new IP
        user, city, ips, priv, mb = admins[rng.integers(len(admins))]
        t0 = rand_time().normalize() + pd.Timedelta(hours=float(rng.uniform(2, 4)))
        attack_rows("off_hours_privileged", f"OP{k}", [dict(
            user=user, src_ip=_ip(rng), country=city[1], lat=city[2], lon=city[3], privileged=True,
            timestamp=t0, success=True)])
        rows[-1]["mb_out"] = round(float(mb * rng.uniform(1, 3)), 2)

    logs = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    logs.insert(0, "event_id", np.arange(len(logs)))
    return logs

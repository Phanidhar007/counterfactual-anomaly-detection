"""Synthetic log-anomaly / insider-threat dataset generator.

Generates a labelled set of user-day "behaviour snapshots". Each row is a
per-user, per-day summary of authentication and resource-access activity
typical of an enterprise SIEM/Access log feed.

Features
--------
login_hour        : hour of the most common login (0-23); normals cluster 8-18
login_frequency   : number of distinct logins that day
access_count      : number of resource/file accesses
session_duration  : total minutes authenticated
unusual_hour      : 1 if any login occurred outside 6:00-20:00
data_volume_mb    : total MB downloaded/exfiltrated from sensitive shares
weekend_flag      : 1 if most activity was on a weekend
outside_vpn       : 1 if any access came from outside the corporate VPN

Anomalous users (the "insider threat" / compromised-account pattern) are
sampled with shifted behaviour: off-hours logins, high data volume to
sensitive shares, low frequency but high volume (automated exfiltration),
weekend work, or access from outside the VPN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "login_hour",
    "login_frequency",
    "access_count",
    "session_duration",
    "unusual_hour",
    "data_volume_mb",
    "weekend_flag",
    "outside_vpn",
]


def generate_data(
    n_normal: int = 1600,
    n_anomalous: int = 240,
    seed: int = 42,
    as_frame: bool = True,
) -> np.ndarray | pd.DataFrame:
    """Return (n_normal + n_anomalous) behaviour snapshots with a 'label' col.

    If `as_frame` is False the label column is dropped and only the feature
    matrix (np.float32) is returned — useful for quick model prototyping.
    """
    rng = np.random.default_rng(seed)

    # ---- normal behaviour ----
    normal_hour = rng.normal(9.0, 2.2, n_normal).clip(6, 20)
    normal_freq = rng.poisson(3.0, n_normal).astype(float)
    normal_access = rng.poisson(40.0, n_normal).astype(float)
    normal_dur = rng.normal(300.0, 90.0, n_normal).clip(15, 720)
    normal_unusual = rng.binomial(1, 0.03, n_normal).astype(float)
    normal_vol = rng.gamma(2.0, 3.0, n_normal)
    normal_weekend = rng.binomial(1, 0.05, n_normal).astype(float)
    normal_vpn = rng.binomial(1, 0.02, n_normal).astype(float)

    # ---- anomalous behaviour (4 archetypes) ----
    quarters = n_anomalous // 4
    n_an = n_anomalous

    # archetype A: off-hours logins + unusual hour
    an_hour = rng.choice([0, 1, 2, 22, 23], size=quarters).astype(float)
    an_freq = rng.poisson(5.0, quarters).astype(float)
    an_access = rng.poisson(35.0, quarters).astype(float)
    an_dur = rng.normal(420.0, 120.0, quarters).clip(15, 720)
    an_unusual = np.ones(quarters, dtype=float)
    an_vol = rng.gamma(4.0, 8.0, quarters)
    an_weekend = rng.binomial(1, 0.4, quarters).astype(float)
    an_vpn = rng.binomial(1, 0.3, quarters).astype(float)

    # archetype B: mass exfiltration (huge data volume to sensitive shares)
    b_hour = rng.normal(10.0, 3.0, quarters).clip(6, 20)
    b_freq = rng.poisson(1.5, quarters).astype(float)
    b_access = rng.poisson(120.0, quarters).astype(float)
    b_dur = rng.normal(480.0, 150.0, quarters).clip(15, 720)
    b_unusual = rng.binomial(1, 0.1, quarters).astype(float)
    b_vol = rng.gamma(3.0, 25.0, quarters)  # tens-to-hundreds of MB
    b_weekend = rng.binomial(1, 0.2, quarters).astype(float)
    b_vpn = rng.binomial(1, 0.1, quarters).astype(float)

    # archetype C: night/weekend automation (low freq, high volume)
    c_hour = rng.normal(2.5, 1.5, quarters).clip(0, 5)
    c_freq = rng.poisson(1.0, quarters).astype(float)
    c_access = rng.poisson(200.0, quarters).astype(float)
    c_dur = rng.normal(600.0, 90.0, quarters).clip(15, 720)
    c_unusual = np.ones(quarters, dtype=float)
    c_vol = rng.gamma(3.0, 12.0, quarters)
    c_weekend = np.ones(quarters, dtype=float)
    c_vpn = rng.binomial(1, 0.2, quarters).astype(float)

    # archetype D: remote / non-VPN odd access
    d_hour = rng.normal(11.0, 4.0, quarters).clip(0, 23)
    d_freq = rng.poisson(6.0, quarters).astype(float)
    d_access = rng.poisson(60.0, quarters).astype(float)
    d_dur = rng.normal(360.0, 140.0, quarters).clip(15, 720)
    d_unusual = rng.binomial(1, 0.3, quarters).astype(float)
    d_vol = rng.gamma(2.0, 9.0, quarters)
    d_weekend = rng.binomial(1, 0.15, quarters).astype(float)
    d_vpn = np.ones(quarters, dtype=float)

    tail = n_an - 4 * quarters
    if tail > 0:
        an_hour = np.concatenate([an_hour, rng.choice([0, 1, 22, 23], size=tail).astype(float)])
        an_freq = np.concatenate([an_freq, rng.poisson(4.0, tail).astype(float)])
        an_access = np.concatenate([an_access, rng.poisson(90.0, tail).astype(float)])
        an_dur = np.concatenate([an_dur, rng.normal(500.0, 150.0, tail).clip(15, 720)])
        an_unusual = np.concatenate([an_unusual, np.ones(tail, dtype=float)])
        an_vol = np.concatenate([an_vol, rng.gamma(3.0, 15.0, tail)])
        an_weekend = np.concatenate([an_weekend, rng.binomial(1, 0.3, tail).astype(float)])
        an_vpn = np.concatenate([an_vpn, rng.binomial(1, 0.25, tail).astype(float)])

    an_hour = np.concatenate([an_hour, b_hour, c_hour, d_hour])
    an_freq = np.concatenate([an_freq, b_freq, c_freq, d_freq])
    an_access = np.concatenate([an_access, b_access, c_access, d_access])
    an_dur = np.concatenate([an_dur, b_dur, c_dur, d_dur])
    an_unusual = np.concatenate([an_unusual, b_unusual, c_unusual, d_unusual])
    an_vol = np.concatenate([an_vol, b_vol, c_vol, d_vol])
    an_weekend = np.concatenate([an_weekend, b_weekend, c_weekend, d_weekend])
    an_vpn = np.concatenate([an_vpn, b_vpn, c_vpn, d_vpn])

    norm = np.column_stack([normal_hour, normal_freq, normal_access, normal_dur,
                            normal_unusual, normal_vol, normal_weekend, normal_vpn])
    anom = np.column_stack([an_hour, an_freq, an_access, an_dur,
                            an_unusual, an_vol, an_weekend, an_vpn])

    X = np.vstack([norm, anom]).astype(np.float32)
    y = np.concatenate([np.zeros(n_normal, dtype=int),
                        np.ones(n_an, dtype=int)])

    # shuffle rows so labels are not grouped
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    if not as_frame:
        return X, y

    df = pd.DataFrame(X, columns=FEATURES)
    df["label"] = y  # 0 = normal, 1 = anomalous
    return df


if __name__ == "__main__":
    d = generate_data()
    print(d.shape)
    print(d["label"].value_counts())
    print(d.groupby("label")[FEATURES].mean().T)

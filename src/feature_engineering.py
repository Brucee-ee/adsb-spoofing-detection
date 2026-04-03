# feature_engineering.py
# ──────────────────────────────────────────────────────────────────────────────
# Takes raw ADS-B snapshot CSVs and engineers features for ML.
#
# The key insight behind ADS-B spoofing detection:
# Spoofed signals often violate the laws of physics — an aircraft can't
# teleport 500km in 10 seconds, or climb at 10,000 ft/min from cruising altitude.
# We build features that capture these physical inconsistencies.
#
# This script processes a single snapshot CSV for now. Later we'll extend it
# to compare across multiple snapshots (time-series features).
# ──────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import os
import glob

# ── Physical Constants ────────────────────────────────────────────────────────

# These are rough but realistic bounds for commercial/general aviation
MAX_REALISTIC_SPEED       = 350.0    # m/s (~680 knots) — faster = suspicious
MAX_REALISTIC_CLIMB_RATE  = 30.0     # m/s (~6000 ft/min) — faster = suspicious
MAX_REALISTIC_ALTITUDE    = 13000.0  # metres (~42,600 ft) — higher = suspicious
MIN_FLYING_ALTITUDE       = 100.0    # metres — below this, aircraft should be on_ground

# ── Load Data ─────────────────────────────────────────────────────────────────

def load_latest_snapshot():
    """
    Finds the most recent snapshot CSV in the data/ folder and loads it.
    """

    # Glob all snapshot files
    files = glob.glob("data/adsb_snapshot_*.csv")

    if not files:
        print("No snapshot files found in data/ — run fetch_data.py first")
        return None

    # Sort by filename (which contains timestamp) and take the latest
    latest = sorted(files)[-1]
    print(f"Loading {latest}...")

    df = pd.read_csv(latest)
    print(f"Loaded {len(df)} aircraft records")
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df):
    """
    Takes raw ADS-B data and adds engineered features.

    Each feature is designed to capture something that could indicate
    a spoofed or anomalous broadcast.
    """

    print("\nEngineering features...")

    # ── 1. Speed anomaly flag ─────────────────────────────────────────────────
    # Real aircraft very rarely exceed ~330 m/s (Mach 1 territory)
    # Anything above our threshold is physically suspicious
    df["speed_anomaly"] = (df["velocity"] > MAX_REALISTIC_SPEED).astype(int)

    # ── 2. Altitude anomaly flag ──────────────────────────────────────────────
    # Commercial aircraft cruise below ~13,000m
    # Higher than that is either military, balloon, or spoofed
    df["altitude_anomaly"] = (df["baro_altitude"] > MAX_REALISTIC_ALTITUDE).astype(int)

    # ── 3. Climb rate anomaly flag ────────────────────────────────────────────
    # Vertical rate is in m/s — extreme values suggest spoofed data
    # We take absolute value because descending fast is also suspicious
    df["climb_rate_anomaly"] = (df["vertical_rate"].abs() > MAX_REALISTIC_CLIMB_RATE).astype(int)

    # ── 4. Ground inconsistency flag ──────────────────────────────────────────
    # If on_ground is True but altitude says the aircraft is flying — suspicious
    # Real grounded aircraft should report altitude close to 0
    df["ground_inconsistency"] = (
        (df["on_ground"] == True) & (df["baro_altitude"] > MIN_FLYING_ALTITUDE)
    ).astype(int)

    # ── 5. Altitude vs velocity inconsistency ─────────────────────────────────
    # Aircraft at very high altitude should be moving fast (cruise speed)
    # If something is at 10,000m but barely moving — suspicious
    high_alt    = df["baro_altitude"] > 8000          # above ~26,000 ft
    slow_speed  = df["velocity"] < 100                # slower than ~200 knots
    df["altitude_velocity_mismatch"] = (high_alt & slow_speed).astype(int)

    # ── 6. Missing critical fields ────────────────────────────────────────────
    # Legitimate aircraft usually broadcast position, altitude, and velocity
    # Missing values can indicate a garbled or spoofed message
    df["missing_position"]  = (df["latitude"].isna()  | df["longitude"].isna()).astype(int)
    df["missing_altitude"]  = df["baro_altitude"].isna().astype(int)
    df["missing_velocity"]  = df["velocity"].isna().astype(int)

    # ── 7. Composite anomaly score ────────────────────────────────────────────
    # Sum up all the binary flags — the higher the score, the more suspicious
    # This is our rough "suspicion score" before proper ML classification
    anomaly_cols = [
        "speed_anomaly",
        "altitude_anomaly",
        "climb_rate_anomaly",
        "ground_inconsistency",
        "altitude_velocity_mismatch",
        "missing_position",
        "missing_altitude",
        "missing_velocity",
    ]
    df["anomaly_score"] = df[anomaly_cols].sum(axis=1)

    print("Features engineered:")
    for col in anomaly_cols + ["anomaly_score"]:
        print(f"  {col}: {df[col].sum()} flagged")

    return df


# ── Save ──────────────────────────────────────────────────────────────────────

def save_features(df):
    """
    Saves the feature-engineered DataFrame to data/features.csv
    """
    os.makedirs("data", exist_ok=True)
    filepath = "data/features.csv"
    df.to_csv(filepath, index=False)
    print(f"\nSaved feature-engineered data to {filepath}")
    return filepath


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    df = load_latest_snapshot()

    if df is not None:
        df = engineer_features(df)

        # Show the most suspicious aircraft
        suspicious = df[df["anomaly_score"] > 0].sort_values("anomaly_score", ascending=False)
        print(f"\nTop suspicious aircraft ({len(suspicious)} flagged):")
        print(suspicious[["icao24", "callsign", "origin_country",
                           "baro_altitude", "velocity",
                           "on_ground", "anomaly_score"]].head(10).to_string(index=False))

        save_features(df)
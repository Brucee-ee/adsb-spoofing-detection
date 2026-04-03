# train.py
# ──────────────────────────────────────────────────────────────────────────────
# Trains an Isolation Forest model to detect anomalous ADS-B broadcasts.
#
# Why Isolation Forest?
# We don't have labelled "this is definitely spoofed" data — that's rare in
# real security datasets. Isolation Forest is an unsupervised anomaly detection
# algorithm that doesn't need labels. It works by randomly partitioning the
# data and flagging points that are easy to isolate as anomalies.
#
# Think of it like this: normal aircraft all behave similarly (cruise altitude,
# normal speed, valid position). Anomalies are weird outliers that stand out
# immediately — the algorithm finds them by how few "cuts" it takes to isolate them.
#
# Docs: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
# ──────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# ── Config ────────────────────────────────────────────────────────────────────

# Isolation Forest contamination — estimated proportion of anomalies in data
# 0.05 means we expect roughly 5% of broadcasts to be anomalous
# This is a tunable parameter — adjust based on domain knowledge
CONTAMINATION = 0.05

RANDOM_STATE = 42  # for reproducibility

# These are the features we'll feed into the model
# We exclude identifiers (icao24, callsign) and the anomaly_score we built manually
FEATURE_COLS = [
    "baro_altitude",
    "velocity",
    "vertical_rate",
    "geo_altitude",
    "speed_anomaly",
    "altitude_anomaly",
    "climb_rate_anomaly",
    "ground_inconsistency",
    "altitude_velocity_mismatch",
    "missing_position",
    "missing_altitude",
    "missing_velocity",
]

# ── Load Data ─────────────────────────────────────────────────────────────────

def load_features():
    """
    Loads the feature-engineered CSV produced by feature_engineering.py
    """
    filepath = "data/features.csv"

    if not os.path.exists(filepath):
        print("features.csv not found — run feature_engineering.py first")
        return None

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df):
    """
    Selects features, fills missing values, and scales the data.

    Isolation Forest can't handle NaN values so we fill them with the
    column median — a safe default that doesn't distort the distribution.
    """

    X = df[FEATURE_COLS].copy()

    # Fill NaNs with column median
    # We use median over mean because it's more robust to outliers
    X = X.fillna(X.median())

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Features used: {FEATURE_COLS}")

    # Scale features so no single feature dominates due to magnitude
    # e.g. altitude (0–13000) vs binary flags (0 or 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


# ── Train ─────────────────────────────────────────────────────────────────────

def train_model(X_scaled):
    """
    Trains an Isolation Forest on the scaled feature matrix.

    Isolation Forest outputs:
      -1 = anomaly (potential spoof)
       1 = normal (legitimate broadcast)
    """

    print(f"\nTraining Isolation Forest (contamination={CONTAMINATION})...")

    model = IsolationForest(
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_estimators=100,   # number of trees — more = more stable but slower
        n_jobs=-1           # use all CPU cores
    )

    model.fit(X_scaled)
    print("Training complete")

    return model


# ── Evaluate ──────────────────────────────────────────────────────────────────

def evaluate(model, X_scaled, df):
    """
    Runs predictions and adds results back to the original DataFrame.
    Also prints a breakdown of flagged aircraft.
    """

    # predict() returns -1 (anomaly) or 1 (normal)
    predictions = model.predict(X_scaled)

    # score_samples() returns the anomaly score — lower = more anomalous
    scores = model.score_samples(X_scaled)

    # Convert -1/1 to readable labels
    df = df.copy()
    df["if_prediction"] = predictions
    df["if_label"]      = df["if_prediction"].map({1: "Normal", -1: "Anomaly"})
    df["if_score"]      = scores  # lower score = more suspicious

    # Summary
    n_anomalies = (predictions == -1).sum()
    n_normal    = (predictions == 1).sum()
    print(f"\nResults:")
    print(f"  Normal broadcasts : {n_normal}")
    print(f"  Anomalies flagged : {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")

    # Show most suspicious aircraft
    anomalies = df[df["if_prediction"] == -1].sort_values("if_score")
    print(f"\nTop 10 most suspicious aircraft:")
    print(anomalies[["icao24", "callsign", "origin_country",
                      "baro_altitude", "velocity", "on_ground",
                      "anomaly_score", "if_score"]].head(10).to_string(index=False))

    return df


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(df):
    """
    Saves two plots to assets/:
    1. Anomaly score distribution
    2. Altitude vs velocity scatter coloured by prediction
    """

    os.makedirs("assets", exist_ok=True)

    # ── Plot 1: Isolation Forest score distribution ───────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["if_score"], bins=80, color="#1f77b4", edgecolor="white", linewidth=0.3)
    ax.axvline(df[df["if_label"] == "Anomaly"]["if_score"].max(),
               color="red", linestyle="--", linewidth=1.5, label="Anomaly threshold")
    ax.set_xlabel("Isolation Forest Anomaly Score (lower = more suspicious)")
    ax.set_ylabel("Number of Aircraft")
    ax.set_title("ADS-B Anomaly Score Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets/score_distribution.png", dpi=150)
    plt.close()
    print("Saved assets/score_distribution.png")

    # ── Plot 2: Altitude vs velocity coloured by prediction ───────────────────
    colours = df["if_label"].map({"Normal": "#1f77b4", "Anomaly": "#d62728"})

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["velocity"], df["baro_altitude"],
               c=colours, alpha=0.3, s=5)

    # Add a legend manually
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=8, label="Normal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=8, label="Anomaly"),
    ]
    ax.legend(handles=legend_elements)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Barometric Altitude (m)")
    ax.set_title("ADS-B Broadcasts — Altitude vs Velocity", fontsize=13, fontweight="bold", pad=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets/altitude_vs_velocity.png", dpi=150)
    plt.close()
    print("Saved assets/altitude_vs_velocity.png")


# ── Save Model ────────────────────────────────────────────────────────────────

def save_model(model, scaler):
    """
    Saves the trained model and scaler to the model/ folder.
    We save the scaler too so we can use the exact same transformation
    when making predictions on new data later.
    """

    os.makedirs("model", exist_ok=True)
    joblib.dump(model,  "model/isolation_forest.pkl")
    joblib.dump(scaler, "model/scaler.pkl")
    print("\nSaved model/isolation_forest.pkl")
    print("Saved model/scaler.pkl")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    df = load_features()

    if df is not None:
        X_scaled, scaler = preprocess(df)
        model             = train_model(X_scaled)
        df_results        = evaluate(model, X_scaled, df)
        plot_results(df_results)
        save_model(model, scaler)

        # Save results with predictions attached
        df_results.to_csv("data/results.csv", index=False)
        print("\nSaved data/results.csv")
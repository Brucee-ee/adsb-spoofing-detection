# ADS-B Spoofing Detection

Detecting anomalous aircraft transponder broadcasts using unsupervised machine learning.

ADS-B (Automatic Dependent Surveillance-Broadcast) is the system aircraft use to broadcast
their position, speed, and altitude to air traffic control and other aircraft. The problem?
It has zero authentication or encryption — anyone can receive, replay, or inject fake signals.
This project pulls real flight data and flags broadcasts that violate physical flight laws.

---

## How It Works

1. **Fetch** — pull a live snapshot of all visible aircraft worldwide from the OpenSky Network API
2. **Feature engineering** — extract kinematic anomaly features (speed, altitude, climb rate, ground inconsistencies)
3. **Train** — fit an Isolation Forest to detect outliers without needing labelled spoof data
4. **Flag** — surface the most suspicious broadcasts ranked by anomaly score

---

## Why Isolation Forest?

Labelled ADS-B spoofing datasets are rare in the real world — you can't just grab a CSV of
confirmed spoofed flights. Isolation Forest is an unsupervised anomaly detection algorithm
that doesn't need labels. It randomly partitions the data and flags anything that's easy to
isolate as an outlier. Normal aircraft all behave similarly. Spoofed ones stand out.

---

## Features Engineered

| Feature | Description |
|---|---|
| `speed_anomaly` | Velocity exceeds 350 m/s (~680 knots) |
| `altitude_anomaly` | Altitude above 13,000m (~42,600 ft) |
| `climb_rate_anomaly` | Vertical rate exceeds 30 m/s (~6,000 ft/min) |
| `ground_inconsistency` | Flagged on-ground but reporting flying altitude |
| `altitude_velocity_mismatch` | High altitude but near-zero speed |
| `missing_position` | No latitude/longitude in broadcast |
| `missing_altitude` | No altitude reported |
| `missing_velocity` | No velocity reported |
| `anomaly_score` | Sum of all binary flags — composite suspicion score |

---

## Results

Tested on a live snapshot of **11,168 aircraft** pulled from OpenSky Network.

- Normal broadcasts: **10,609**
- Anomalies flagged: **559 (5.0%)**

### Anomaly Score Distribution

![Score Distribution](assets/score_distribution.png)

### Altitude vs Velocity — Anomalies Highlighted

![Altitude vs Velocity](assets/altitude_vs_velocity.png)

### Notable Flagged Aircraft

| ICAO24 | Callsign | Country | Issue |
|---|---|---|---|
| 600850 | AHY019 | Azerbaijan | Missing altitude, near-threshold speed (376 m/s), score 3 |
| 4b5dca | RU2 | Switzerland | Missing altitude and velocity |
| a6995d | SCU2 | United States | Airborne but no altitude — possible military suppression |

---

## Dataset

Live ADS-B data pulled from the [OpenSky Network](https://opensky-network.org/) public REST API.
No account required. Data reflects a real-time global snapshot of all visible aircraft.

---

## Stack

- `requests` — API data fetching
- `pandas` / `numpy` — data processing
- `scikit-learn` — Isolation Forest
- `matplotlib` — visualisation
- `joblib` — model serialisation

---

## Project Structure

---

## Run It Yourself
```bash
git clone https://github.com/Brucee-ee/adsb-spoofing-detection
cd adsb-spoofing-detection
pip install -r requirements.txt

python src/fetch_data.py          # pull a live snapshot
python src/feature_engineering.py # engineer features
python src/train.py               # train and evaluate
```

---

## Limitations & Future Work

- No ground truth labels — anomaly rate is set by the `contamination` parameter, not measured against confirmed spoofs
- Single snapshot only — time-series comparison across multiple snapshots would catch trajectory inconsistencies
- Kinematic features only — RF signal fingerprinting would add a stronger detection layer
- Could extend to real-time streaming with OpenSky's WebSocket API

---

*Built as part of a cybersecurity/ML portfolio targeting defence sector applications.*
*Second-year Computer Science student @ Swansea University.*
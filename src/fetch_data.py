# fetch_data.py
# ──────────────────────────────────────────────────────────────────────────────
# Pulls live ADS-B flight data from the OpenSky Network public REST API.
#
# ADS-B (Automatic Dependent Surveillance-Broadcast) is the system aircraft
# use to broadcast their position, speed, and altitude. Crucially, it has
# NO authentication or encryption — anyone can receive or spoof these signals.
#
# OpenSky Network aggregates real ADS-B data from ground receivers worldwide
# and exposes it via a free API. No account needed for live data.
#
# Docs: https://openskynetwork.github.io/opensky-api/rest.html
# ──────────────────────────────────────────────────────────────────────────────

import requests
import pandas as pd
import os
from datetime import datetime
from datetime import datetime, timezone

# ── API Config ────────────────────────────────────────────────────────────────

# OpenSky public endpoint — no API key needed for live snapshots
API_URL = "https://opensky-network.org/api/states/all"

# Column names as defined in the OpenSky docs
# Each "state vector" is one aircraft's broadcast at a point in time
COLUMNS = [
    "icao24",           # Unique 24-bit ICAO aircraft identifier (hex)
    "callsign",         # Flight callsign (e.g. BAW123)
    "origin_country",   # Country the aircraft is registered in
    "time_position",    # Unix timestamp of last position update
    "last_contact",     # Unix timestamp of last signal received
    "longitude",        # Decimal degrees (-180 to 180)
    "latitude",         # Decimal degrees (-90 to 90)
    "baro_altitude",    # Barometric altitude in metres
    "on_ground",        # True if aircraft is on the ground
    "velocity",         # Ground speed in m/s
    "true_track",       # Heading in degrees (0 = North, clockwise)
    "vertical_rate",    # Climb/descent rate in m/s (negative = descending)
    "sensors",          # IDs of receivers that picked up the signal
    "geo_altitude",     # GPS altitude in metres
    "squawk",           # Transponder squawk code (4-digit)
    "spi",              # Special purpose indicator flag
    "position_source",  # 0=ADS-B, 1=ASTERIX, 2=MLAT, 3=FLARM
]

# ── Fetch Function ────────────────────────────────────────────────────────────

def fetch_live_flights():
    """
    Hits the OpenSky API and returns a DataFrame of all currently
    visible aircraft worldwide.

    Returns None if the request fails (API has rate limits for anonymous users
    — roughly 1 request per 10 seconds).
    """

    print("Fetching live ADS-B data from OpenSky Network...")

    try:
        # Make the GET request — timeout after 15 seconds
        response = requests.get(API_URL, timeout=15)
        response.raise_for_status()  # raises an error for 4xx/5xx responses

    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None

    data = response.json()

    # The API returns a dict with 'time' and 'states'
    # 'states' is a list of lists — one per aircraft
    if not data.get("states"):
        print("No flight data returned — API may be rate limiting you.")
        return None

    print(f"Got {len(data['states'])} aircraft in snapshot")

    # Turn the list of lists into a tidy DataFrame
    df = pd.DataFrame(data["states"], columns=COLUMNS)

    # Drop the 'sensors' column — it's internal receiver metadata, not useful for ML
    df = df.drop(columns=["sensors"])

    # Add a human-readable timestamp so we know when this snapshot was taken
    df["snapshot_time"] = datetime.fromtimestamp(data["time"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    return df


# ── Save Function ─────────────────────────────────────────────────────────────

def save_snapshot(df):
    """
    Saves the DataFrame as a CSV in the data/ folder.
    Filename includes the timestamp so multiple snapshots don't overwrite each other.
    """

    os.makedirs("data", exist_ok=True)

    # Build a filename using current UTC time
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    filepath = f"data/adsb_snapshot_{timestamp}.csv"

    df.to_csv(filepath, index=False)
    print(f"Saved to {filepath}")
    return filepath


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    df = fetch_live_flights()

    if df is not None:
        # Quick sanity check — print first few rows
        print("\nSample data:")
        print(df[["icao24", "callsign", "origin_country",
                   "latitude", "longitude", "baro_altitude",
                   "velocity", "on_ground"]].head(10).to_string(index=False))

        save_snapshot(df)
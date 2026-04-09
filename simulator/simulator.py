"""
HPDC Casting – Shot Simulator
==============================
Reads shots.csv row-by-row and sends each shot to the FastAPI backend
every 2 seconds (simulating real-time machine data).

Usage:
  python simulator/simulator.py
"""

import os, time, requests, json
import pandas as pd
import numpy  as np

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "shots.csv")
API_URL     = "http://127.0.0.1:8000/predict_both"
INTERVAL_S  = 100        # seconds between shots
MAX_SHOTS   = None        # set to int (e.g. 20) to limit run; None = all

# ──────────────────────────────────────────────
# COLUMN MAP: CSV → API field names
# ──────────────────────────────────────────────
COL_MAP = {
    "Status"           : "Status",
    "Lo-V"             : "Lo_V",
    "Hi-V"             : "Hi_V",
    "V-rise"           : "V_rise",
    "Intensify"        : "Intensify",
    "P-rise"           : "P_rise",
    "Biscuit_Thick"    : "Biscuit_Thick",
    "Cast pressure"    : "Cast_pressure",
    "Metal temperature": "Metal_temperature",
    "No.of pores"      : "No_of_pores",
}

# ──────────────────────────────────────────────
# LOAD & CLEAN DATA
# ──────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.drop(columns=[c for c in df.columns if "Unnamed" in c], inplace=True)
    df.rename(columns={k: v for k, v in COL_MAP.items() if k in df.columns}, inplace=True)
    # create binary defect column for prev_defect tracking
    df["defect"] = (df.get("No_of_pores", pd.Series(0, index=df.index)) > 0).astype(int)
    # fill missing values
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df

# ──────────────────────────────────────────────
# PRINT HELPERS
# ──────────────────────────────────────────────
def print_banner():
    print("\n" + "═" * 65)
    print("  🏭  HPDC CASTING  –  REAL-TIME SHOT SIMULATOR")
    print("  📡  Endpoint:", API_URL)
    print("  ⏱   Interval: every", INTERVAL_S, "seconds")
    print("═" * 65 + "\n")

def print_result(shot_no, row, response: dict):
    early = response["early"]
    full  = response.get("full")
    decision = response["decision"]

    e_label = "🔴 DEFECT" if early["prediction"] == 1 else "🟢 OK"
    f_label = ("🔴 DEFECT" if full["prediction"] == 1 else "🟢 OK") if full else "⏭  SKIPPED"

    print(f"─── Shot #{shot_no:04d} ───────────────────────────────────────────")
    print(f"  Actual pores   : {row.get('No_of_pores', '?')}")
    print(f"  ⚡ EARLY model : {e_label}  (prob={early['probability_defect']:.3f}, "
          f"{early['confidence']})  [{early['latency_ms']:.1f} ms]")
    if full:
        print(f"  📊 FULL model  : {f_label}   (prob={full['probability_defect']:.3f}, "
              f"{full['confidence']})  [{full['latency_ms']:.1f} ms]")
    print(f"  🏁 DECISION    : {decision}")
    print(f"  💬 {response['message']}")

    if decision == "STOPPED":
        print("\n  ╔══════════════════════════════════════╗")
        print("  ║  ⚠️   MACHINE STOP SIMULATED          ║")
        print("  ║  Early detection saved processing time ║")
        print("  ╚══════════════════════════════════════╝\n")

# ──────────────────────────────────────────────
# MAIN SIMULATOR LOOP
# ──────────────────────────────────────────────
def run():
    print_banner()

    df     = load_data()
    total  = len(df) if MAX_SHOTS is None else min(MAX_SHOTS, len(df))
    prev_defect = 0

    stats = {"total": 0, "early_defects": 0, "full_defects": 0, "stopped": 0}

    for i in range(total):
        row = df.iloc[i].to_dict()

        # Build payload
        payload = {
            "Status"           : float(row.get("Status",            0)),
            "Lo_V"             : float(row.get("Lo_V",              0)),
            "Hi_V"             : float(row.get("Hi_V",              0)),
            "V_rise"           : float(row.get("V_rise",            0)),
            "Intensify"        : float(row.get("Intensify",         0)),
            "P_rise"           : float(row.get("P_rise",            0)),
            "Biscuit_Thick"    : float(row.get("Biscuit_Thick",     0)),
            "Cast_pressure"    : float(row.get("Cast_pressure",     0)),
            "Metal_temperature": float(row.get("Metal_temperature", 0)),
            "prev_defect"      : prev_defect,
        }

        try:
            resp = requests.post(API_URL, json=payload, timeout=5)
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.ConnectionError:
            print(f"\n❌ Cannot connect to API at {API_URL}")
            print("   Make sure the API is running:  python api/main.py\n")
            break
        except Exception as e:
            print(f"  ⚠️  Shot #{i+1} error: {e}")
            continue

        print_result(i + 1, row, result)

        # Update stats
        stats["total"] += 1
        if result["early"]["prediction"] == 1:
            stats["early_defects"] += 1
        if result.get("full") and result["full"]["prediction"] == 1:
            stats["full_defects"] += 1
        if result["decision"] == "STOPPED":
            stats["stopped"] += 1

        # Track prev_defect for next shot
        actual_defect = int(row.get("No_of_pores", 0) > 0)
        prev_defect   = actual_defect

        time.sleep(INTERVAL_S)

    # ── Final summary ──────────────────────────
    print("\n" + "═" * 65)
    print("  📊  SIMULATION COMPLETE – SUMMARY")
    print("═" * 65)
    print(f"  Total shots simulated  : {stats['total']}")
    print(f"  Early warnings fired   : {stats['early_defects']}")
    print(f"  Full model defects     : {stats['full_defects']}")
    print(f"  Machines stops avoided : {stats['stopped']}")
    print("═" * 65 + "\n")

if __name__ == "__main__":
    run()

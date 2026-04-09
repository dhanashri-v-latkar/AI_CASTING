# 🏭 HPDC Casting – Ultra-Early Defect Prediction System

Complete AI + IoT system for **real-time** defect prediction in High Pressure Die Casting.

---

## 📁 Project Structure

```
casting_ai_system/
├── data/
│   └── shots.csv              ← your dataset
├── model/                     ← generated after training
│   ├── model_full.pkl
│   ├── model_early.pkl
│   ├── scaler_full.pkl
│   ├── scaler_early.pkl
│   ├── features_full.pkl
│   └── features_early.pkl
├── training/
│   └── train.py               ← trains both models
├── api/
│   └── main.py                ← FastAPI backend
├── simulator/
│   └── simulator.py           ← sends shots every 2 sec
├── dashboard/
│   └── app.py                 ← Streamlit live dashboard
└── requirements.txt
```

---

## 🚀 Quick Start (Step-by-Step)

### Step 1 – Install dependencies
```bash
cd casting_ai_system
pip install -r requirements.txt
```

### Step 2 – Train both models
```bash
python training/train.py
```
This will:
- Clean and prepare the data
- Apply SMOTE (gentle oversample)
- Train **Model 1** (Full – all features)
- Train **Model 2** (Early – first-ms features only)
- Save all model files to `model/`
- Print a side-by-side comparison table

### Step 3 – Start the FastAPI backend
```bash
# Open a NEW terminal
python api/main.py
```
API will be live at: http://127.0.0.1:8000
Docs at:            http://127.0.0.1:8000/docs

### Step 4 – Start the Streamlit dashboard
```bash
# Open ANOTHER terminal
streamlit run dashboard/app.py
```
Dashboard opens at: http://localhost:8501

### Step 5 – Run the simulator
```bash
# Open YET ANOTHER terminal
python simulator/simulator.py
```
This sends one shot to the API every 2 seconds and prints results.

---

## 🧠 Model Details

| Item | Full Model | Early Model |
|------|-----------|-------------|
| Features | All 9+ features | Status, Lo-V, V-rise, P-rise + prev_defect |
| When available | End of shot | First milliseconds |
| Purpose | Final confirmation | Ultra-early warning |
| Algorithm | RandomForest (300 trees) | RandomForest (300 trees) |
| Class balance | SMOTE + balanced weights | SMOTE + balanced weights |

---

## ⚡ Decision Logic

```
Shot starts → EARLY model runs immediately (first ms)
                  ↓
          Defect predicted?
         /               \
        YES               NO
         ↓                 ↓
  ⚠️ MACHINE STOP    📊 FULL model runs
  (save time/cost)       ↓
                  Defect confirmed?
                 /              \
                YES              NO
                 ↓                ↓
          🛑 REJECT PART   ✅ APPROVE PART
```

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check API is alive |
| `/predict_early` | POST | Early prediction only |
| `/predict_full` | POST | Full prediction only |
| `/predict_both` | POST | Production endpoint (early first) |

### Example request (Python)
```python
import requests

payload = {
    "Status": 0,
    "Lo_V": 0.21,
    "V_rise": 18,
    "P_rise": 24,
    "prev_defect": 0
}

r = requests.post("http://127.0.0.1:8000/predict_early", json=payload)
print(r.json())
```

---

## 🔧 Customisation

| What | Where | How |
|------|-------|-----|
| Change interval | `simulator/simulator.py` | `INTERVAL_S = 2` |
| Limit shots | `simulator/simulator.py` | `MAX_SHOTS = 20` |
| Change threshold | `api/main.py` | `build_action()` function |
| Tune RF | `training/train.py` | `RandomForestClassifier(...)` |
| Adjust SMOTE | `training/train.py` | `target_minority` variable |

---

## 📊 Dashboard Features

- **⚡ EARLY PREDICTION** – huge highlighted card, pulsing red on defect
- **📊 FULL PREDICTION** – shown only if early model doesn't stop machine
- **Live probability chart** – early vs full vs threshold
- **Decision pie chart** – APPROVED / STOPPED / DEFECT_CONFIRMED
- **Shot history table** – last 20 shots with all predictions
- **Auto mode** – automatically advances shots every N seconds

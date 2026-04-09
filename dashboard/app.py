"""
HPDC Casting – Streamlit Dashboard  v2 (with Defect Diagnosis)
"""
import os, time, requests
import numpy  as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express       as px
from   datetime import datetime

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "shots.csv")
API_BASE  = "http://127.0.0.1:8000"

COL_MAP = {
    "Status":"Status","Lo-V":"Lo_V","Hi-V":"Hi_V","V-rise":"V_rise",
    "Intensify":"Intensify","P-rise":"P_rise","Biscuit_Thick":"Biscuit_Thick",
    "Cast pressure":"Cast_pressure","Metal temperature":"Metal_temperature",
    "No.of pores":"No_of_pores",
}

st.set_page_config(page_title="HPDC Defect Prediction", page_icon="🏭", layout="wide")

st.markdown("""
<style>
.early-ok     {background:#00c851;border-radius:14px;padding:24px;text-align:center}
.early-defect {background:#ff4444;border-radius:14px;padding:24px;text-align:center;animation:pulse 1.2s infinite}
.full-ok      {background:#2196F3;border-radius:12px;padding:20px;text-align:center}
.full-defect  {background:#FF6F00;border-radius:12px;padding:20px;text-align:center}
@keyframes pulse{0%,100%{box-shadow:0 0 0 rgba(255,68,68,.5)}50%{box-shadow:0 0 24px rgba(255,68,68,.9)}}
.diag-card    {background:#1a1a2e;border-radius:10px;padding:16px;margin:6px 0;border-left:4px solid}
.diag-critical{border-color:#ff4444}
.diag-high    {border-color:#FF6F00}
.diag-medium  {border-color:#FFD700}
.diag-low     {border-color:#00c851}
.param-bar-bg {background:#333;border-radius:4px;height:8px;margin:4px 0}
.big          {font-size:2.4rem;font-weight:700;color:white}
.sub          {font-size:1rem;color:rgba(255,255,255,.8);margin-top:4px}
</style>
""", unsafe_allow_html=True)

if "history"     not in st.session_state: st.session_state.history     = []
if "shot_idx"    not in st.session_state: st.session_state.shot_idx    = 0
if "prev_defect" not in st.session_state: st.session_state.prev_defect = 0
if "last_result" not in st.session_state: st.session_state.last_result = None

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.drop(columns=[c for c in df.columns if "Unnamed" in c], inplace=True)
    df.rename(columns={k:v for k,v in COL_MAP.items() if k in df.columns}, inplace=True)
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].fillna(df[num].median())
    return df

df_all = load_data()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.title("🏭 HPDC Monitor")
    mode = st.radio("Mode", ["Manual (Next Shot)", "Auto"])
    auto_interval = st.slider("Auto interval (sec)", 1, 10, 2) if "Auto" in mode else None
    try:
        r = requests.get(f"{API_BASE}/health", timeout=2)
        st.success("✅ API Connected") if r.status_code == 200 else st.error("❌ API Error")
    except:
        st.error("❌ API Offline\nRun: python api/main.py")
    st.metric("Dataset size", f"{len(df_all)} shots")
    st.metric("Current shot", st.session_state.shot_idx + 1)

st.markdown("## 🏭 HPDC Ultra-Early Defect Prediction + Diagnosis")
st.caption(f"Updated: {datetime.now().strftime('%H:%M:%S')}")
st.markdown("---")

def send_shot():
    idx = st.session_state.shot_idx % len(df_all)
    row = df_all.iloc[idx].to_dict()
    payload = {
        "Status":float(row.get("Status",0)), "Lo_V":float(row.get("Lo_V",0)),
        "Hi_V":float(row.get("Hi_V",0)), "V_rise":float(row.get("V_rise",0)),
        "Intensify":float(row.get("Intensify",0)), "P_rise":float(row.get("P_rise",0)),
        "Biscuit_Thick":float(row.get("Biscuit_Thick",0)),
        "Cast_pressure":float(row.get("Cast_pressure",0)),
        "Metal_temperature":float(row.get("Metal_temperature",0)),
        "prev_defect":st.session_state.prev_defect,
    }
    try:
        resp    = requests.post(f"{API_BASE}/predict_both", json=payload, timeout=5)
        result  = resp.json()
    except Exception as e:
        st.error(f"API error: {e}"); return

    actual = int(row.get("No_of_pores", 0) > 0)
    st.session_state.history.append({
        "shot": idx+1, "actual": actual,
        "early_pred": result["early"]["prediction"],
        "early_prob": result["early"]["probability_defect"],
        "full_pred":  result.get("full",{}).get("prediction") if result.get("full") else None,
        "full_prob":  result.get("full",{}).get("probability_defect") if result.get("full") else None,
        "decision":   result["decision"],
        "timestamp":  datetime.now().strftime("%H:%M:%S"),
    })
    st.session_state.last_result = result
    st.session_state.prev_defect = actual
    st.session_state.shot_idx   += 1

# ── Controls ────────────────────────────────────────────────
c1, c2, _ = st.columns([1,1,4])
with c1:
    if st.button("▶ Next Shot", use_container_width=True, type="primary"):
        send_shot(); st.rerun()
with c2:
    if st.button("🔄 Reset", use_container_width=True):
        for k in ["history","shot_idx","prev_defect","last_result"]:
            st.session_state[k] = [] if k=="history" else 0 if k in ["shot_idx","prev_defect"] else None
        st.rerun()

if "Auto" in mode and auto_interval:
    time.sleep(auto_interval); send_shot(); st.rerun()

st.markdown("---")
result = st.session_state.last_result

# ── PREDICTION CARDS ────────────────────────────────────────
if result:
    early = result["early"]
    full  = result.get("full")

    col_e, col_f = st.columns([1.2, 1])

    with col_e:
        st.markdown("#### ⚡ ULTRA-EARLY PREDICTION")
        is_def = early["prediction"] == 1
        cls    = "early-defect" if is_def else "early-ok"
        icon   = "🔴" if is_def else "🟢"
        lbl    = "DEFECT DETECTED" if is_def else "NO DEFECT"
        st.markdown(f"""
        <div class="{cls}">
          <div style="font-size:3rem">{icon}</div>
          <div class="big">{lbl}</div>
          <div class="sub">Probability: {early['probability_defect']:.1%} · {early['confidence']}</div>
          <div class="sub">{early['action']}</div>
          <div style="font-size:.8rem;color:rgba(255,255,255,.5);margin-top:4px">
            Latency: {early['latency_ms']:.1f} ms
          </div>
        </div>""", unsafe_allow_html=True)

    with col_f:
        st.markdown("#### 📊 FULL MODEL PREDICTION")
        if full:
            is_def_f = full["prediction"] == 1
            cls_f    = "full-defect" if is_def_f else "full-ok"
            icon_f   = "🔴" if is_def_f else "🟢"
            lbl_f    = "DEFECT CONFIRMED" if is_def_f else "PART APPROVED"
            st.markdown(f"""
            <div class="{cls_f}">
              <div style="font-size:2.4rem">{icon_f}</div>
              <div class="big">{lbl_f}</div>
              <div class="sub">Probability: {full['probability_defect']:.1%} · {full['confidence']}</div>
              <div class="sub">{full['action']}</div>
              <div style="font-size:.8rem;color:rgba(255,255,255,.5);margin-top:4px">
                Latency: {full['latency_ms']:.1f} ms
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#2a2a3e;border-radius:12px;padding:30px;text-align:center;border:2px dashed #ff4444">
              <div style="font-size:2rem">⏭</div>
              <div style="font-size:1.2rem;color:#ff7777;font-weight:600;margin:8px 0">FULL MODEL SKIPPED</div>
              <div style="font-size:.9rem;color:#aaa">Early model stopped the machine.<br>Full shot never completed.</div>
            </div>""", unsafe_allow_html=True)

    # ── DECISION MESSAGE ──────────────────────────────────
    st.markdown("---")
    d = result["decision"]
    if d == "APPROVED":      st.success(result["message"])
    elif d == "STOPPED":     st.error(result["message"])
    else:                    st.warning(result["message"])

    # ── DIAGNOSIS SECTION ─────────────────────────────────
    # Pick the most relevant diagnosis (early if stopped, full if available, early otherwise)
    diag_source = None
    diag_label  = ""
    if d == "STOPPED" and early.get("diagnosis"):
        diag_source = early["diagnosis"]
        diag_label  = "⚡ Early Model Diagnosis"
    elif full and full.get("diagnosis"):
        diag_source = full["diagnosis"]
        diag_label  = "📊 Full Model Diagnosis"
    elif early.get("diagnosis"):
        diag_source = early["diagnosis"]
        diag_label  = "⚡ Early Model Diagnosis"

    if diag_source:
        st.markdown(f"### 🔍 {diag_label} — What Went Wrong?")

        # Overall severity banner
        sev   = diag_source["overall_severity"]
        sev_colors = {"CRITICAL":"#ff4444","HIGH":"#FF6F00","MEDIUM":"#FFD700","LOW":"#00c851","NORMAL":"#888"}
        sev_color  = sev_colors.get(sev, "#888")
        st.markdown(f"""
        <div style="background:{sev_color}22;border:1px solid {sev_color};border-radius:8px;
                    padding:12px 16px;margin-bottom:12px">
          <span style="color:{sev_color};font-weight:600;font-size:1.1rem">
            ● Overall Severity: {sev}
          </span>
          <span style="color:var(--text-color);margin-left:16px;font-size:.95rem">
            {diag_source['anomaly_count']} parameter(s) out of normal range
          </span>
        </div>
        """, unsafe_allow_html=True)

        # Summary
        st.info(f"📋 **Root Cause Summary:** {diag_source['summary']}")

        # Root cause parameters (the faulty ones)
        if diag_source["root_causes"]:
            st.markdown("#### ❌ Faulty Parameters")
            for f in diag_source["root_causes"]:
                sev_c = sev_colors.get(f["severity"], "#888")
                direction_arrow = "▲ TOO HIGH" if f["direction"] == "HIGH" else "▼ TOO LOW"
                direction_color = "#ff6b6b"    if f["direction"] == "HIGH" else "#74b9ff"

                # How far off as a percentage
                pct_off = abs(f["z_score"]) / 3.0 * 100
                bar_w   = min(100, pct_off)

                st.markdown(f"""
                <div class="diag-card diag-{f['severity'].lower()}">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <div>
                      <span style="font-size:1rem;font-weight:600;color:{sev_c}">
                        {f['severity_icon']} {f['label']}
                      </span>
                      <span style="margin-left:10px;font-size:.85rem;color:{direction_color};font-weight:600">
                        {direction_arrow}
                      </span>
                    </div>
                    <span style="font-size:.8rem;color:#aaa">{f['severity']}</span>
                  </div>
                  <div style="margin:8px 0;font-size:.9rem">
                    <span style="color:#fff;font-weight:600">
                      Actual: {f['value']} {f['unit']}
                    </span>
                    <span style="color:#aaa;margin-left:12px">
                      Normal mean: {f['normal_mean']} {f['unit']}
                    </span>
                    <span style="color:#aaa;margin-left:12px">
                      Safe range: {f['normal_range']} {f['unit']}
                    </span>
                  </div>
                  <div class="param-bar-bg">
                    <div style="width:{bar_w}%;background:{sev_c};height:8px;border-radius:4px"></div>
                  </div>
                  <div style="font-size:.85rem;color:#ccc;margin-top:6px">💡 {f['message']}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("#### ⚠️ No single parameter is strongly out of range")
            st.caption("The defect may be caused by a combination of subtle deviations across multiple parameters, or driven by the previous shot history.")

        # All parameters table (collapsible)
        with st.expander("📊 View all parameters status"):
            rows = []
            for f in diag_source["all_findings"]:
                rows.append({
                    "Parameter"    : f["label"],
                    "Value"        : f"{f['value']} {f['unit']}",
                    "Normal Mean"  : f"{f['normal_mean']} {f['unit']}",
                    "Normal Range" : f"{f['normal_range']} {f['unit']}",
                    "Z-Score"      : f['z_score'],
                    "Status"       : f"{f['severity_icon']} {f['severity']}",
                    "Direction"    : f['direction'],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    elif early["prediction"] == 0 and (not full or full["prediction"] == 0):
        st.success("✅ All parameters are within normal operating range. No defect risk.")

# ── HISTORY CHARTS ──────────────────────────────────────────
if st.session_state.history:
    hist = pd.DataFrame(st.session_state.history)
    st.markdown("---")
    st.markdown("### 📈 Live Statistics")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Shots",    len(hist))
    c2.metric("Early Defects",  int(hist["early_pred"].sum()))
    n_full = hist["full_pred"].dropna()
    c3.metric("Full Defects",   int(n_full.sum()) if len(n_full) else 0)
    c4.metric("Actual Defects", int(hist["actual"].sum()))
    c5.metric("Stops",          int((hist["decision"]=="STOPPED").sum()))

    col_ch1, col_ch2 = st.columns(2)
    with col_ch1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["shot"], y=hist["early_prob"],
            name="Early", line=dict(color="#ff4444",width=2.5),
            fill="tozeroy", fillcolor="rgba(255,68,68,0.1)"))
        valid = hist.dropna(subset=["full_prob"])
        if len(valid):
            fig.add_trace(go.Scatter(x=valid["shot"], y=valid["full_prob"],
                name="Full", line=dict(color="#2196F3",width=2,dash="dot")))
        fig.add_hline(y=0.5, line_dash="dash", line_color="orange")
        fig.update_layout(template="plotly_dark", height=260,
            margin=dict(l=10,r=10,t=10,b=30), yaxis=dict(range=[0,1]),
            legend=dict(orientation="h",y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col_ch2:
        counts = hist["decision"].value_counts().reset_index()
        counts.columns = ["Decision","Count"]
        color_map = {"APPROVED":"#00c851","STOPPED":"#ff4444","DEFECT_CONFIRMED":"#ff9800"}
        fig2 = px.pie(counts, names="Decision", values="Count",
            color="Decision", color_discrete_map=color_map, hole=0.4)
        fig2.update_layout(template="plotly_dark", height=260,
            margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**📋 Shot History (latest 20)**")
    display = hist.tail(20)[["shot","timestamp","actual","early_pred",
                              "early_prob","full_pred","full_prob","decision"]].copy()
    display.columns = ["Shot","Time","Actual","Early","Early Prob","Full","Full Prob","Decision"]
    display["Early Prob"] = display["Early Prob"].map("{:.3f}".format)
    display["Full Prob"]  = display["Full Prob"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
    st.dataframe(display, use_container_width=True, height=280)

st.markdown("---")
st.caption("🏭 HPDC Casting Defect Prediction + Diagnosis System v2.0")

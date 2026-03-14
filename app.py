import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import re
import joblib
import os
from collections import Counter
from scipy.stats import kurtosis, skew
from scipy.fft import fft
from scipy.signal import welch

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="GearGuard — Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  GLOBAL STYLES
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:        #0b0d12;
    --surface:   #13161e;
    --surface2:  #191d27;
    --border:    #1e2330;
    --border2:   #252a38;
    --accent:    #00e5ff;
    --accent2:   #ff4b6e;
    --text:      #dde1eb;
    --muted:     #5a6178;
    --muted2:    #8892a8;
    --healthy:   #00c896;
    --broken:    #ff4b6e;
    --mono:      'Space Mono', monospace;
    --sans:      'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: var(--sans) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

footer { display: none !important; }
#MainMenu { display: none !important; }

/* Hide only the top bar background, keep the sidebar toggle visible */
[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

/* Keep sidebar toggle button always visible */
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}
button[kind="headerNoPadding"],
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    color: var(--accent) !important;
}

.block-container {
    padding: 2rem 2.8rem 4rem 2.8rem !important;
    max-width: 1180px !important;
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    padding: 2.2rem 2.6rem;
    background: linear-gradient(135deg, #0d1520 0%, #0b0d12 70%);
    border: 1px solid var(--border);
    border-top: 2px solid var(--accent);
    border-radius: 14px;
    margin-bottom: 2.2rem;
}
.hero::before {
    content: '⚙';
    position: absolute;
    right: 2rem; top: 50%;
    transform: translateY(-50%);
    font-size: 8rem;
    opacity: 0.03;
    pointer-events: none;
}
.hero-eyebrow {
    font-family: var(--mono);
    font-size: 0.6rem;
    letter-spacing: 0.22em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-family: var(--mono);
    font-size: 2rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.03em;
    margin: 0 0 0.4rem;
}
.hero-title span { color: var(--accent); }
.hero-sub {
    font-size: 0.92rem;
    color: var(--muted2);
    font-weight: 300;
    max-width: 520px;
    margin: 0;
}

/* Section label */
.section-label {
    font-family: var(--mono);
    font-size: 0.6rem;
    letter-spacing: 0.22em;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* Metric grid */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.6rem;
}
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.05rem 1.2rem;
}
.metric-name {
    font-family: var(--mono);
    font-size: 0.57rem;
    letter-spacing: 0.14em;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.metric-val {
    font-family: var(--mono);
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1;
}
.metric-unit {
    font-size: 0.67rem;
    color: var(--muted);
    margin-left: 3px;
}

/* Result card */
.result-card {
    display: flex;
    align-items: flex-start;
    gap: 1.5rem;
    padding: 1.8rem 2.2rem;
    border-radius: 14px;
    margin: 1.2rem 0 1.8rem;
}
.result-healthy {
    background: linear-gradient(120deg, rgba(0,200,150,0.08), rgba(0,200,150,0.02));
    border: 1.5px solid var(--healthy);
}
.result-broken {
    background: linear-gradient(120deg, rgba(255,75,110,0.10), rgba(255,75,110,0.02));
    border: 1.5px solid var(--broken);
}
.result-icon { font-size: 2.6rem; line-height: 1; margin-top: 0.1rem; }
.result-eyebrow {
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.25rem;
}
.result-value-h { font-family:var(--mono); font-size:1.6rem; font-weight:700; color:var(--healthy); line-height:1.1; }
.result-value-b { font-family:var(--mono); font-size:1.6rem; font-weight:700; color:var(--broken);  line-height:1.1; }
.result-desc { font-size:0.84rem; color:var(--muted2); margin-top:0.4rem; font-weight:300; }

.conf-row { display:flex; align-items:center; gap:0.8rem; margin-top:0.8rem; }
.conf-label { font-family:var(--mono); font-size:0.62rem; color:var(--muted); white-space:nowrap; }
.conf-track { flex:1; height:5px; background:rgba(255,255,255,0.06); border-radius:4px; max-width:220px; overflow:hidden; }
.conf-fill  { height:100%; border-radius:4px; }
.conf-pct-h { font-family:var(--mono); font-size:0.78rem; font-weight:700; color:var(--healthy); }
.conf-pct-b { font-family:var(--mono); font-size:0.78rem; font-weight:700; color:var(--broken);  }

.vote-row   { display:flex; align-items:center; gap:0.6rem; margin-top:0.35rem; }
.vote-label { font-family:var(--mono); font-size:0.6rem; color:var(--muted); width:55px; flex-shrink:0; }
.vote-track { flex:1; height:4px; background:rgba(255,255,255,0.06); border-radius:3px; max-width:200px; overflow:hidden; }
.vote-fill-h { height:100%; border-radius:3px; background:var(--healthy); }
.vote-fill-b { height:100%; border-radius:3px; background:var(--broken); }
.vote-count  { font-family:var(--mono); font-size:0.62rem; color:var(--muted2); width:40px; text-align:right; }

/* Info box */
.info-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.3rem;
    font-size: 0.84rem;
    color: var(--muted2);
    line-height: 1.65;
}
.info-box strong { color: var(--text); }
.info-box code {
    background: var(--border);
    padding: 1px 5px;
    border-radius: 3px;
    font-family: var(--mono);
    font-size: 0.77rem;
}

/* Upload */
[data-testid="stFileUploader"] > div {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border2) !important;
    border-radius: 10px !important;
}

/* Button */
.stButton > button {
    background: transparent !important;
    border: 1.5px solid var(--accent) !important;
    color: var(--accent) !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    padding: 0.65rem 2.2rem !important;
    border-radius: 7px !important;
    transition: all 0.15s !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: var(--accent) !important;
    color: #000 !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    padding: 2px !important;
}
[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
    border-radius: 6px !important;
    color: var(--muted2) !important;
}
[aria-selected="true"] { background:var(--surface2) !important; color:var(--accent) !important; }

/* Sidebar model badge */
.model-badge {
    background: rgba(0,229,255,0.05);
    border: 1px solid rgba(0,229,255,0.14);
    border-radius: 9px;
    padding: 0.85rem 1rem;
    margin-bottom: 1.1rem;
    font-family: var(--mono);
}
.dot-live {
    display: inline-block;
    width: 7px; height: 7px;
    background: var(--healthy);
    border-radius: 50%;
    margin-right: 5px;
    animation: pulse 2s infinite;
    vertical-align: middle;
}
@keyframes pulse {
    0%,100% { opacity:1; box-shadow:0 0 0 0 rgba(0,200,150,0.4); }
    50%      { opacity:.5; box-shadow:0 0 0 4px rgba(0,200,150,0); }
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
WINDOW_SIZE = 2000
FS          = 20000
PLOT_BG     = "#0b0d12"
PLOT_FG     = "#13161e"
ACCENT      = "#00e5ff"
ACCENT2     = "#ff4b6e"
HEALTHY_C   = "#00c896"
BROKEN_C    = "#ff4b6e"
MUTED       = "#5a6178"
TEXT        = "#dde1eb"

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def _mpl_style(fig, axes):
    fig.patch.set_facecolor(PLOT_BG)
    for ax in (axes if hasattr(axes, '__iter__') else [axes]):
        ax.set_facecolor(PLOT_FG)
        ax.tick_params(colors=MUTED, labelsize=7.5)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e2330")
        ax.grid(color="#1e2330", linewidth=0.5, linestyle="--", alpha=0.7)

def extract_features(signal):
    s = signal.flatten()
    mean  = np.mean(s); std = np.std(s); rms = np.sqrt(np.mean(s**2))
    peak  = np.max(np.abs(s)); kurt = kurtosis(s); sk = skew(s)
    crest = peak / rms if rms != 0 else 0
    shape = rms / np.mean(np.abs(s)) if np.mean(np.abs(s)) != 0 else 0
    fv    = np.abs(fft(s))
    return np.array([mean, std, rms, peak, kurt, sk, crest, shape,
                     np.mean(fv), np.std(fv), np.max(fv), np.sum(fv**2)])

def predict_windowed(signal, model, scaler, pca):
    windows = [signal[i:i + WINDOW_SIZE]
               for i in range(0, len(signal) - WINDOW_SIZE, WINDOW_SIZE)]
    if not windows:
        windows = [signal]
    feats   = np.array([extract_features(w) for w in windows])
    feats   = scaler.transform(feats)
    feats   = pca.transform(feats)
    preds   = model.predict(feats)
    probs   = model.predict_proba(feats)
    classes = list(model.classes_)
    counts  = Counter(str(p) for p in preds)
    final   = counts.most_common(1)[0][0]
    idx     = classes.index(final)
    conf    = float(probs[:, idx].mean())
    return final, conf, dict(counts), len(windows)

@st.cache_resource
def load_models():
    base    = os.path.join(os.path.dirname(__file__), "models")
    model   = joblib.load(os.path.join(base, "model.pkl"))
    scaler  = joblib.load(os.path.join(base, "scaler.pkl"))
    pca_obj = joblib.load(os.path.join(base, "pca.pkl"))
    try:
        name = joblib.load(os.path.join(base, "model_name.pkl"))
    except Exception:
        name = "SVM"
    return model, scaler, pca_obj, name

def parse_signal(uploaded_file):
    uploaded_file.seek(0)
    vals = []
    for line in uploaded_file:
        line = line.decode("utf-8", errors="ignore")
        nums = re.findall(r"[-+]?\d*\.\d+e[+-]?\d+|[-+]?\d*\.\d+|\d+", line)
        for n in nums:
            vals.append(float(n))
    return np.array(vals)

# ─────────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────────
model, scaler, pca, model_name = load_models()

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:"Space Mono",monospace;font-size:1.05rem;font-weight:700;
                color:#00e5ff;margin-bottom:1.6rem;letter-spacing:-0.01em;'>
        ⚙&nbsp; GearGuard
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='model-badge'>
        <div style='color:#5a6178;font-size:0.58rem;letter-spacing:0.15em;margin-bottom:5px;'>
            <span class='dot-live'></span>ACTIVE MODEL
        </div>
        <div style='color:#dde1eb;font-size:0.9rem;font-weight:700;'>{model_name}</div>
        <div style='color:#5a6178;font-size:0.63rem;margin-top:4px;'>97.4 % validation accuracy</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box' style='margin-bottom:1.1rem;'>
        <strong>How it works</strong><br><br>
        Upload any <code>.txt</code> vibration file.
        A <strong>2 000-sample</strong> sliding window passes over the signal.
        12 time- and frequency-domain features are extracted per window,
        then a majority vote across all windows gives the final diagnosis.
        <br><br>
        <span style='color:#dde1eb;'>🟢 Healthy</span> — Normal operation<br>
        <span style='color:#ff4b6e;'>🔴 Broken</span> — Broken tooth fault
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
        <strong>Feature Set (12)</strong><br><br>
        Mean · Std Dev · RMS · Peak<br>
        Kurtosis · Skewness<br>
        Crest Factor · Shape Factor<br>
        FFT Mean · FFT Std · FFT Max<br>
        Spectral Energy<br><br>
        <span style='color:#5a6178;font-size:0.78rem;'>
        Pre-processing: StandardScaler + PCA (95 % variance retained)
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='font-family:"Space Mono",monospace;font-size:0.55rem;
                color:#252a38;text-align:center;margin-top:1.6rem;letter-spacing:0.1em;'>
        PREDICTIVE MAINTENANCE · v2.0
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <div class='hero-eyebrow'>Condition Monitoring System</div>
    <h1 class='hero-title'>Gear<span>Guard</span></h1>
    <p class='hero-sub'>
        Real-time gearbox fault detection via vibration signal analysis.
        Upload sensor data to diagnose broken tooth faults instantly.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  UPLOAD
# ─────────────────────────────────────────────
st.markdown("<div class='section-label'>01 — Upload Signal</div>", unsafe_allow_html=True)
uploaded = st.file_uploader("Vibration sensor file (.txt)", type=["txt"], label_visibility="collapsed")

if not uploaded:
    st.markdown("""
    <div class='info-box' style='text-align:center;padding:2.5rem 1.5rem;'>
        <div style='font-size:2.5rem;margin-bottom:0.8rem;'>📡</div>
        <strong>No signal loaded</strong><br>
        <span style='font-size:0.82rem;'>
            Drop a <code>.txt</code> vibration file above to begin analysis.
        </span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
#  PARSE
# ─────────────────────────────────────────────
with st.spinner("Parsing signal data…"):
    signal = parse_signal(uploaded)

if len(signal) == 0:
    st.error("Could not extract numeric data. Please verify the file format.")
    st.stop()

n_samples = len(signal)
n_windows = max(1, (n_samples - WINDOW_SIZE) // WINDOW_SIZE)
rms_val   = float(np.sqrt(np.mean(signal**2)))
peak_val  = float(np.max(np.abs(signal)))
kurt_val  = float(kurtosis(signal))
crest_val = float(peak_val / rms_val) if rms_val else 0

# ─────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<div class='section-label'>02 — Signal Statistics</div>", unsafe_allow_html=True)
st.markdown(f"""
<div class='metric-grid'>
    <div class='metric-card'>
        <div class='metric-name'>Samples</div>
        <div class='metric-val'>{n_samples:,}<span class='metric-unit'>pts</span></div>
    </div>
    <div class='metric-card'>
        <div class='metric-name'>RMS Level</div>
        <div class='metric-val'>{rms_val:.4f}<span class='metric-unit'>g</span></div>
    </div>
    <div class='metric-card'>
        <div class='metric-name'>Peak</div>
        <div class='metric-val'>{peak_val:.4f}<span class='metric-unit'>g</span></div>
    </div>
    <div class='metric-card'>
        <div class='metric-name'>Kurtosis</div>
        <div class='metric-val'>{kurt_val:.3f}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  VISUALISATION
# ─────────────────────────────────────────────
st.markdown("<div class='section-label'>03 — Signal Analysis</div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["  Waveform  ", "  Frequency Spectrum  ", "  Distribution & Energy  "])
DISP = min(10000, n_samples)

with tab1:
    fig, ax = plt.subplots(figsize=(11, 3))
    t = np.arange(DISP) / FS
    ax.plot(t, signal[:DISP], color=ACCENT, linewidth=0.55, alpha=0.92)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude (g)", fontsize=8)
    ax.set_title(f"Vibration Waveform  ·  {uploaded.name}", fontsize=8.5, color=TEXT, pad=8)
    _mpl_style(fig, ax)
    plt.tight_layout(pad=0.4)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab2:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.1))
    seg = signal[:min(40000, n_samples)]
    f_arr, pxx = welch(seg, fs=FS, nperseg=2048)
    axes[0].semilogy(f_arr, pxx, color=ACCENT2, linewidth=0.9, alpha=0.92)
    axes[0].set_xlabel("Frequency (Hz)", fontsize=8)
    axes[0].set_ylabel("PSD", fontsize=8)
    axes[0].set_title("Power Spectral Density (Welch)", fontsize=8.5, color=TEXT, pad=8)
    axes[0].set_xlim(0, FS / 2)

    seg2    = signal[:min(8192, n_samples)]
    fft_mag = np.abs(fft(seg2))[:len(seg2) // 2]
    freqs   = np.fft.fftfreq(len(seg2), d=1 / FS)[:len(seg2) // 2]
    axes[1].plot(freqs, fft_mag, color=ACCENT, linewidth=0.7, alpha=0.85)
    axes[1].set_xlabel("Frequency (Hz)", fontsize=8)
    axes[1].set_ylabel("|FFT|", fontsize=8)
    axes[1].set_title("FFT Magnitude Spectrum", fontsize=8.5, color=TEXT, pad=8)
    axes[1].set_xlim(0, FS / 2)
    _mpl_style(fig, axes)
    plt.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab3:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.1))
    axes[0].hist(signal, bins=100, color=ACCENT, alpha=0.72, edgecolor="none", density=True)
    axes[0].set_xlabel("Amplitude (g)", fontsize=8)
    axes[0].set_ylabel("Density", fontsize=8)
    axes[0].set_title("Amplitude Distribution", fontsize=8.5, color=TEXT, pad=8)

    chunk   = 500
    n_c     = n_samples // chunk
    rms_env = [np.sqrt(np.mean(signal[i*chunk:(i+1)*chunk]**2)) for i in range(n_c)]
    axes[1].fill_between(range(n_c), rms_env, color=ACCENT2, alpha=0.4, linewidth=0)
    axes[1].plot(rms_env, color=ACCENT2, linewidth=1.0)
    axes[1].set_xlabel("Window index", fontsize=8)
    axes[1].set_ylabel("RMS (g)", fontsize=8)
    axes[1].set_title(f"Energy Envelope (chunk = {chunk} pts)", fontsize=8.5, color=TEXT, pad=8)
    _mpl_style(fig, axes)
    plt.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────
#  PREDICTION
# ─────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<div class='section-label'>04 — Fault Diagnosis</div>", unsafe_allow_html=True)

col_btn, col_info = st.columns([1, 3])
with col_btn:
    run = st.button("⚡  Run Diagnosis")
with col_info:
    st.markdown(
        f"<div style='color:{MUTED};font-size:0.8rem;line-height:3;'>"
        f"Classifying <strong style='color:{TEXT}'>{n_windows}</strong> windows × "
        f"<strong style='color:{TEXT}'>{WINDOW_SIZE}</strong> pts via "
        f"<strong style='color:{TEXT}'>{model_name}</strong> + majority vote</div>",
        unsafe_allow_html=True,
    )

if run:
    with st.spinner("Running diagnosis…"):
        pred, conf, vote_counts, total_w = predict_windowed(signal, model, scaler, pca)

    conf_pct   = round(conf * 100, 2)
    is_healthy = pred == "Healthy"
    color      = HEALTHY_C if is_healthy else BROKEN_C
    icon       = "✅" if is_healthy else "⚠️"
    label      = "Gearbox Healthy" if is_healthy else "Broken Tooth Fault Detected"
    css_class  = "result-healthy" if is_healthy else "result-broken"
    val_class  = "result-value-h" if is_healthy else "result-value-b"
    cpct_cls   = "conf-pct-h" if is_healthy else "conf-pct-b"
    desc       = ("No fault signatures detected. Vibration profile is within normal operating parameters."
                  if is_healthy else
                  "Broken tooth fault signature detected in the vibration spectrum. Immediate inspection recommended.")

    h_votes = vote_counts.get("Healthy", 0)
    b_votes = vote_counts.get("Broken", 0)
    total_v = max(h_votes + b_votes, 1)
    h_pct   = round(100 * h_votes / total_v)
    b_pct   = round(100 * b_votes / total_v)

    st.markdown(f"""
    <div class='result-card {css_class}'>
        <div class='result-icon'>{icon}</div>
        <div style='flex:1;'>
            <div class='result-eyebrow'>Diagnosis Result</div>
            <div class='{val_class}'>{label}</div>
            <div class='result-desc'>{desc}</div>
            <div class='conf-row'>
                <div class='conf-label'>CONFIDENCE</div>
                <div class='conf-track'>
                    <div class='conf-fill' style='width:{conf_pct}%;background:{color};'></div>
                </div>
                <div class='{cpct_cls}'>{conf_pct}%</div>
            </div>
            <div style='margin-top:0.75rem;'>
                <div style='font-family:"Space Mono",monospace;font-size:0.57rem;
                            letter-spacing:0.13em;color:#5a6178;text-transform:uppercase;margin-bottom:0.35rem;'>
                    Window Votes &nbsp;({total_v} windows)
                </div>
                <div class='vote-row'>
                    <div class='vote-label'>Healthy</div>
                    <div class='vote-track'><div class='vote-fill-h' style='width:{h_pct}%'></div></div>
                    <div class='vote-count'>{h_votes}</div>
                </div>
                <div class='vote-row'>
                    <div class='vote-label'>Broken</div>
                    <div class='vote-track'><div class='vote-fill-b' style='width:{b_pct}%'></div></div>
                    <div class='vote-count'>{b_votes}</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature analysis ──
    st.markdown("<div class='section-label'>05 — Feature Analysis</div>", unsafe_allow_html=True)

    feat_names = ["Mean", "Std Dev", "RMS", "Peak", "Kurtosis", "Skewness",
                  "Crest", "Shape", "FFT Mean", "FFT Std", "FFT Max", "Spec. Energy"]
    feat_vals  = extract_features(signal)
    feat_norm  = feat_vals / (np.max(np.abs(feat_vals)) + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

    # Bar chart
    x     = np.arange(len(feat_names))
    clrs  = [color if abs(v) > 0.15 else MUTED for v in feat_norm]
    axes[0].bar(x, feat_norm, color=clrs, alpha=0.85, width=0.6, zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(feat_names, rotation=35, ha="right", fontsize=7)
    axes[0].set_title("Normalised Feature Vector", fontsize=8.5, color=TEXT, pad=8)
    axes[0].axhline(0, color=MUTED, linewidth=0.5, linestyle="--")

    # Radar chart
    N      = len(feat_names)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]
    vals_r = np.abs(feat_norm).tolist() + [np.abs(feat_norm[0])]

    ax_r = plt.subplot(1, 2, 2, polar=True)
    ax_r.set_facecolor(PLOT_FG)
    ax_r.plot(angles, vals_r, color=color, linewidth=1.6, alpha=0.9)
    ax_r.fill(angles, vals_r, color=color, alpha=0.14)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(feat_names, fontsize=6.2, color=MUTED)
    ax_r.set_yticklabels([])
    ax_r.spines["polar"].set_color("#1e2330")
    ax_r.grid(color="#1e2330", linewidth=0.5)
    ax_r.set_title("Feature Radar", fontsize=8.5, color=TEXT, pad=14)
    fig.patch.set_facecolor(PLOT_BG)
    _mpl_style(fig, [axes[0]])
    plt.tight_layout(pad=0.6)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

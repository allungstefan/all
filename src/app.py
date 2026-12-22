import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from tensorflow import keras
from xgboost import XGBClassifier

# ==============================
# Konfigurasi Halaman & CSS Responsif (Dark/Light Safe)
# ==============================
st.set_page_config(
    page_title="Smart Crop Damage Classifier",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #14532d 0%, #15803d 55%, #0f766e 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(20, 83, 45, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: clamp(1.5rem, 2.5vw, 2.05rem);
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.45rem 0 0.85rem 0;
        opacity: 0.92;
        font-size: 0.98rem;
        color: #ecfdf5;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background: rgba(22, 163, 74, 0.08);
        border: 1px solid rgba(22, 163, 74, 0.30);
        padding: 14px 16px;
        border-radius: 12px;
        transition: transform 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
    }
    .status-pill {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.5rem;
    }
    .status-ok {
        background: rgba(22, 163, 74, 0.18);
        border: 1px solid #16a34a;
        color: #4ade80;
    }
    .status-warn {
        background: rgba(234, 88, 12, 0.18);
        border: 1px solid #ea580c;
        color: #fb923c;
    }
    .status-danger {
        background: rgba(220, 38, 38, 0.18);
        border: 1px solid #dc2626;
        color: #f87171;
    }
    .section-note {
        padding: 0.85rem 1rem;
        border-radius: 10px;
        border-left: 4px solid #16a34a;
        background: rgba(22, 163, 74, 0.08);
        font-size: 0.92rem;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================
# Konstanta (sinkron dengan src/train.py)
# ==============================
MODEL_DIR = Path(__file__).resolve().parent / "model"

RAW_NUM_COLS = [
    "Estimated_Insects_Count",
    "Number_Doses_Week",
    "Number_Weeks_Used",
    "Number_Weeks_Quit",
]
RAW_CAT_COLS = [
    "Crop_Type",
    "Soil_Type",
    "Pesticide_Use_Category",
    "Season",
]
REQUIRED_RAW_COLS = RAW_NUM_COLS + RAW_CAT_COLS

ENGINEERED_NUM_COLS = [
    "Estimated_Insects_Count",
    "Number_Doses_Week",
    "Number_Weeks_Used",
    "Number_Weeks_Quit",
    "Weeks_Used_Was_Missing",
    "Insects_Log",
    "Total_Doses",
    "Insects_per_Dose",
    "Doses_per_Insect",
    "Total_Duration",
    "Active_Exposure_Ratio",
    "Dose_x_Exposure",
]

CLASS_LABELS = {
    0: "Sehat (Alive)",
    1: "Rusak - Penyebab Lain / Hama",
    2: "Rusak - Pestisida",
}
SHORT_LABELS = ["0: Sehat", "1: Lain/Hama", "2: Pestisida"]

CLASS_COLORS = {
    CLASS_LABELS[0]: "#16a34a",
    CLASS_LABELS[1]: "#ea580c",
    CLASS_LABELS[2]: "#dc2626",
}

RECOMMENDATIONS = {
    0: (
        "Pertahankan jadwal pemantauan rutin dan gunakan pestisida secara terukur "
        "(prinsip Pengendalian Hama Terpadu / PHT) agar tanaman tetap sehat hingga panen."
    ),
    1: (
        "Lakukan inspeksi lapangan terhadap populasi serangga/hama, kondisi kelembapan, dan nutrisi tanah. "
        "Pertimbangkan pengendalian mekanis/hayati sebelum menaikkan dosis pestisida."
    ),
    2: (
        "Waspadai paparan atau overdosis pestisida. Evaluasi pengurangan dosis per minggu, "
        "beri jeda masa tunggu aplikasi, dan pertimbangkan rotasi bahan aktif yang lebih aman."
    ),
}

CROP_MAP = {0: "0 - Tipe Tanaman 0", 1: "1 - Tipe Tanaman 1"}
SOIL_MAP = {0: "0 - Tipe Tanah 0", 1: "1 - Tipe Tanah 1"}
PESTICIDE_MAP = {
    1: "1 - Tidak Pernah (Never)",
    2: "2 - Pernah Menggunakan (Previously Used)",
    3: "3 - Sedang Menggunakan (Currently Using)",
}
SEASON_MAP = {1: "1 - Musim 1", 2: "2 - Musim 2", 3: "3 - Musim 3"}


# ==============================
# Helper Functions
# ==============================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Harus identik dengan engineer_features() pada src/train.py."""
    out = pd.DataFrame(index=df.index)

    insects = pd.to_numeric(df["Estimated_Insects_Count"], errors="coerce").astype(float)
    doses = pd.to_numeric(df["Number_Doses_Week"], errors="coerce").astype(float)
    weeks_used = pd.to_numeric(df["Number_Weeks_Used"], errors="coerce").astype(float)
    weeks_quit = pd.to_numeric(df["Number_Weeks_Quit"], errors="coerce").astype(float)
    pest_cat = pd.to_numeric(df["Pesticide_Use_Category"], errors="coerce").astype(float)

    weeks_missing_flag = weeks_used.isna().astype(float)
    mask_never = (pest_cat == 1.0) & weeks_used.isna()
    weeks_used = weeks_used.where(~mask_never, 0.0)

    insects_pos = np.maximum(insects, 0.0)
    doses_pos = np.maximum(doses, 0.0)
    weeks_used_pos = np.maximum(weeks_used, 0.0)
    weeks_quit_pos = np.maximum(weeks_quit, 0.0)

    total_doses = doses_pos * weeks_used_pos
    total_duration = weeks_used_pos + weeks_quit_pos
    active_exposure_ratio = weeks_used_pos / (total_duration + 1.0)

    out["Estimated_Insects_Count"] = insects_pos
    out["Number_Doses_Week"] = doses_pos
    out["Number_Weeks_Used"] = weeks_used_pos
    out["Number_Weeks_Quit"] = weeks_quit_pos
    out["Weeks_Used_Was_Missing"] = weeks_missing_flag
    out["Insects_Log"] = np.log1p(insects_pos)
    out["Total_Doses"] = total_doses
    out["Insects_per_Dose"] = insects_pos / (doses_pos + 1.0)
    out["Doses_per_Insect"] = doses_pos / (insects_pos + 1.0)
    out["Total_Duration"] = total_duration
    out["Active_Exposure_Ratio"] = active_exposure_ratio
    out["Dose_x_Exposure"] = total_doses * active_exposure_ratio

    for col in RAW_CAT_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    return out[ENGINEERED_NUM_COLS + RAW_CAT_COLS]


def apply_multipliers(probs: np.ndarray, mults: list[float]) -> np.ndarray:
    scaled = probs * np.asarray(mults, dtype=float)
    denom = np.clip(scaled.sum(axis=-1, keepdims=True), 1e-12, None)
    return scaled / denom


def clean_plotly_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=38, b=16),
    )
    return fig


def render_hero(title: str, subtitle: str, badges: list[str]) -> None:
    badges_html = "".join(f'<span class="hero-badge">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div class="hero-badges">{badges_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model ensemble dan artefak pra-pemrosesan...")
def load_artifacts():
    required_files = [
        "preprocessor.pkl",
        "xgb_model.json",
        "hgb_model.pkl",
        "fnn_model.keras",
        "hasil_evaluasi.json",
    ]
    missing = [f for f in required_files if not (MODEL_DIR / f).exists()]
    if missing:
        return None, missing

    preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
    hgb_model = joblib.load(MODEL_DIR / "hgb_model.pkl")

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(MODEL_DIR / "xgb_model.json"))

    fnn_model = keras.models.load_model(str(MODEL_DIR / "fnn_model.keras"))

    with open(MODEL_DIR / "hasil_evaluasi.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    expected_dim = eval_data["dataset_info"]["processed_features_count"]
    fnn_dim = fnn_model.input_shape[-1]
    if fnn_dim != expected_dim:
        st.error(
            f"Mismatch fitur: FNN mengharapkan {fnn_dim} fitur, "
            f"sedangkan metadata mencatat {expected_dim} fitur. Jalankan ulang `pdm run train`."
        )

    return {
        "preprocessor": preprocessor,
        "xgb": xgb_model,
        "hgb": hgb_model,
        "fnn": fnn_model,
        "eval": eval_data,
    }, []


def predict_all_models(
    X_proc: np.ndarray, artifacts: dict, use_balanced: bool
) -> dict[str, np.ndarray]:
    weights = artifacts["eval"]["tuning"]["ensemble_weights"]
    mults = artifacts["eval"]["tuning"]["class_multipliers"]

    p_xgb = artifacts["xgb"].predict_proba(X_proc)
    p_fnn = artifacts["fnn"].predict(X_proc, batch_size=1024, verbose=0)
    p_hgb = artifacts["hgb"].predict_proba(X_proc)
    p_ens = (
        weights["xgboost"] * p_xgb
        + weights["fnn"] * p_fnn
        + weights["histgb"] * p_hgb
    )
    if use_balanced:
        p_ens_out = apply_multipliers(p_ens, mults)
    else:
        p_ens_out = p_ens

    return {
        "Ensemble": p_ens_out,
        "XGBoost Tuned": p_xgb,
        "FNN (Keras)": p_fnn,
        "HistGB": p_hgb,
    }


def render_prediction_card(
    title: str, probs: np.ndarray, is_adjusted: bool = False, show_rec: bool = True
) -> int:
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class]) * 100
    label = CLASS_LABELS[pred_class]
    pill_cls = (
        "status-ok"
        if pred_class == 0
        else ("status-warn" if pred_class == 1 else "status-danger")
    )
    score_label = "Skor Keputusan (Normalized)" if is_adjusted else "Confidence Score"

    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(
            f'<span class="status-pill {pill_cls}">{label}</span>',
            unsafe_allow_html=True,
        )
        st.metric(score_label, f"{confidence:.2f}%")

        prob_df = pd.DataFrame(
            {
                "Status": [CLASS_LABELS[i] for i in [0, 1, 2]],
                "Probabilitas (%)": [float(probs[i]) * 100 for i in [0, 1, 2]],
            }
        )
        fig = px.bar(
            prob_df,
            x="Probabilitas (%)",
            y="Status",
            orientation="h",
            range_x=[0, 100],
            color="Status",
            color_discrete_map=CLASS_COLORS,
            text_auto=".2f",
        )
        fig.update_layout(showlegend=False)
        clean_plotly_layout(fig, height=220)
        st.plotly_chart(fig, use_container_width=True)

        if show_rec:
            st.markdown(
                f'<div class="section-note"><strong>Saran Agronomi:</strong> {RECOMMENDATIONS[pred_class]}</div>',
                unsafe_allow_html=True,
            )
    return pred_class


# ==============================
# Load Artefak
# ==============================
artifacts, missing_files = load_artifacts()
if artifacts is None:
    st.title("🌱 Smart Crop Damage Classifier")
    st.error(
        f"Artefak model belum lengkap di `{MODEL_DIR}`: {', '.join(missing_files)}.\n\n"
        "Pastikan `src/train.py` sudah versi terbaru, lalu jalankan **`pdm run train`** terlebih dahulu."
    )
    st.stop()

eval_data = artifacts["eval"]
info = eval_data["dataset_info"]
tuning = eval_data["tuning"]
models_eval = eval_data["models"]
weights = tuning["ensemble_weights"]
mults = tuning["class_multipliers"]

# ==============================
# Sidebar
# ==============================
st.sidebar.markdown("## 🌱 Crop Damage AI")
st.sidebar.caption("XGBoost + FNN + HistGB Ensemble")

page = st.sidebar.radio(
    "Navigasi Halaman:",
    [
        "Beranda & EDA",
        "Prediksi Tunggal",
        "Prediksi Batch (CSV)",
        "Performa & Tuning Model",
    ],
)

st.sidebar.divider()
decision_mode = st.sidebar.radio(
    "Mode Keputusan Ensemble:",
    [
        "Standar (Akurasi Tinggi)",
        "Sensitif Risiko (Optimal Macro F1)",
    ],
    help=(
        "Mode Standar memakai probabilitas kalibrasi asli. "
        "Mode Sensitif Risiko memakai multiplier kelas hasil optimasi validation set "
        "agar lebih peka mendeteksi kerusakan langka (kelas 1 & 2)."
    ),
)
use_balanced = decision_mode.startswith("Sensitif")

st.sidebar.divider()
st.sidebar.markdown("**Ringkasan Performa Test Set**")
st.sidebar.write(
    f"- **Ensemble Standar Acc:** `{models_eval['ensemble_standard']['accuracy']:.4f}`\n"
    f"- **Ensemble Macro-F1:** `{models_eval['ensemble_balanced']['f1_macro']:.4f}`\n"
    f"- **Bobot (XGB/FNN/HGB):** `{weights['xgboost']:.2f} / {weights['fnn']:.2f} / {weights['histgb']:.2f}`\n"
    f"- **Fitur:** `{info['raw_features_count']} → {info['engineered_features_count']} → {info['processed_features_count']}`"
)

# ==============================
# HALAMAN 1: Beranda & EDA
# ==============================
if page == "Beranda & EDA":
    render_hero(
        "🌱 Smart Crop Damage Classifier",
        "Klasifikasi Status Kerusakan Tanaman Akibat Hama & Pestisida dengan Feature Engineering, Hyperparameter Tuning, dan Soft-Voting Ensemble",
        [
            f"{info['dataset_rows']:,} Data".replace(",", "."),
            f"{info['processed_features_count']} Fitur Terproses",
            f"Best Acc: {models_eval['ensemble_standard']['accuracy'] * 100:.2f}%",
            f"Best Macro F1: {models_eval['ensemble_balanced']['f1_macro']:.4f}",
        ],
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data Latih", f"{info['dataset_rows']:,}".replace(",", "."))
    k2.metric(
        "Peningkatan Fitur",
        f"{info['raw_features_count']} → {info['engineered_features_count']}",
        delta=f"+{info['engineered_features_count'] - info['raw_features_count']} rekayasa",
    )
    k3.metric(
        "Akurasi (Ensemble Standar)",
        f"{models_eval['ensemble_standard']['accuracy'] * 100:.2f}%",
        delta=f"{(models_eval['ensemble_standard']['accuracy'] - models_eval['baseline_xgb']['accuracy']) * 100:+.2f}% vs baseline",
    )
    k4.metric(
        "Macro F1 (Ensemble Tuned)",
        f"{models_eval['ensemble_balanced']['f1_macro']:.4f}",
        delta=f"{models_eval['ensemble_balanced']['f1_macro'] - models_eval['baseline_xgb']['f1_macro']:+.4f} vs baseline",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi Kelas Target (Crop_Damage)")
        total_rows = info["dataset_rows"]
        dist_df = pd.DataFrame(
            [
                {
                    "Status": CLASS_LABELS[int(k)],
                    "Jumlah": v,
                    "Persen": round(v / total_rows * 100, 2),
                }
                for k, v in info["class_distribution"].items()
            ]
        )
        fig_dist = px.bar(
            dist_df,
            x="Status",
            y="Jumlah",
            color="Status",
            color_discrete_map=CLASS_COLORS,
            text="Persen",
        )
        fig_dist.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_dist.update_layout(showlegend=False)
        clean_plotly_layout(fig_dist, 340)
        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:
        st.subheader("Proporsi Kerusakan per Kategori Pestisida")
        pest_df = pd.DataFrame(info["damage_by_pesticide"])
        pest_df["Kategori"] = pest_df["pesticide_cat"].map(PESTICIDE_MAP)
        pest_df["Status"] = pest_df["crop_damage"].map(CLASS_LABELS)
        pest_totals = pest_df.groupby("Kategori")["count"].transform("sum")
        pest_df["Persentase"] = pest_df["count"] / pest_totals * 100
        fig_pest = px.bar(
            pest_df,
            x="Kategori",
            y="Persentase",
            color="Status",
            barmode="stack",
            color_discrete_map=CLASS_COLORS,
            text_auto=".1f",
        )
        clean_plotly_layout(fig_pest, 340)
        st.plotly_chart(fig_pest, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Total Populasi Serangga per Jenis Tanaman")
        crop_df = pd.DataFrame(
            [
                {"Jenis Tanaman": CROP_MAP[int(k)], "Total Serangga": v}
                for k, v in info["insects_by_crop"].items()
            ]
        )
        fig_crop = px.bar(
            crop_df,
            x="Jenis Tanaman",
            y="Total Serangga",
            color="Jenis Tanaman",
            color_discrete_sequence=["#0f766e", "#2563eb"],
            text_auto=".2s",
        )
        fig_crop.update_layout(showlegend=False)
        clean_plotly_layout(fig_crop, 310)
        st.plotly_chart(fig_crop, use_container_width=True)

    with c4:
        st.subheader("Distribusi Kerusakan per Musim")
        season_df = pd.DataFrame(info["damage_by_season"])
        season_df["Musim"] = season_df["season"].map(SEASON_MAP)
        season_df["Status"] = season_df["crop_damage"].map(CLASS_LABELS)
        fig_season = px.bar(
            season_df,
            x="Musim",
            y="count",
            color="Status",
            barmode="group",
            color_discrete_map=CLASS_COLORS,
        )
        fig_season.update_layout(yaxis_title="Jumlah")
        clean_plotly_layout(fig_season, 310)
        st.plotly_chart(fig_season, use_container_width=True)

    with st.expander("Lihat Kamus Fitur Asli & Fitur Rekayasa (Feature Engineering)"):
        st.markdown(
            """
            | Fitur | Tipe | Keterangan |
            | :--- | :--- | :--- |
            | `Estimated_Insects_Count` | Asli (Numerik) | Estimasi jumlah serangga per m² |
            | `Number_Doses_Week` | Asli (Numerik) | Jumlah dosis pestisida per minggu |
            | `Number_Weeks_Used` | Asli (Numerik) | Lama penggunaan pestisida (minggu) |
            | `Number_Weeks_Quit` | Asli (Numerik) | Lama berhenti menggunakan pestisida (minggu) |
            | `Crop_Type`, `Soil_Type`, `Season`, `Pesticide_Use_Category` | Asli (Kategorikal) | Diproses dengan *OneHotEncoder* |
            | `Weeks_Used_Was_Missing` | Rekayasa | Indikator apakah `Number_Weeks_Used` awalnya kosong |
            | `Insects_Log` | Rekayasa | Transformasi `log1p(Estimated_Insects_Count)` |
            | `Total_Doses` | Rekayasa | `Number_Doses_Week × Number_Weeks_Used` |
            | `Insects_per_Dose` & `Doses_per_Insect` | Rekayasa | Rasio intensitas serangga terhadap dosis mingguan |
            | `Total_Duration` & `Active_Exposure_Ratio` | Rekayasa | Rasio durasi aktif pemakaian terhadap total siklus |
            | `Dose_x_Exposure` | Rekayasa | Interaksi total dosis dan proporsi paparan aktif |
            """
        )

# ==============================
# HALAMAN 2: Prediksi Tunggal
# ==============================
elif page == "Prediksi Tunggal":
    render_hero(
        "🔍 Prediksi Status Tanaman",
        "Uji skenario lahan secara real-time dengan preset cepat, visualisasi probabilitas interaktif, dan saran agronomi.",
        [
            f"Mode Aktif: {'Sensitif Risiko' if use_balanced else 'Standar'}",
            "3 Model + Soft-Voting Ensemble",
        ],
    )

    nr = info["numeric_ranges"]
    defaults = {
        "insects_in": int(nr["Estimated_Insects_Count"]["median"]),
        "crop_in": 0,
        "soil_in": 0,
        "season_in": 2,
        "pest_in": 3,
        "doses_in": int(nr["Number_Doses_Week"]["median"]),
        "weeks_used_in": float(nr["Number_Weeks_Used"]["median"]),
        "weeks_quit_in": int(nr["Number_Weeks_Quit"]["median"]),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "pred_history" not in st.session_state:
        st.session_state["pred_history"] = []

    st.markdown("**Preset Skenario Cepat** *(contoh ilustratif untuk demo cepat)*:")
    b1, b2, b3, b4 = st.columns([1, 1, 1, 1])
    if b1.button("🌿 Skenario Sehat", use_container_width=True):
        st.session_state.update(
            insects_in=400, crop_in=1, soil_in=0, season_in=2,
            pest_in=3, doses_in=20, weeks_used_in=15.0, weeks_quit_in=0,
        )
        st.rerun()
    if b2.button("🐛 Risiko Hama / Lain", use_container_width=True):
        st.session_state.update(
            insects_in=2200, crop_in=0, soil_in=0, season_in=2,
            pest_in=1, doses_in=0, weeks_used_in=0.0, weeks_quit_in=0,
        )
        st.rerun()
    if b3.button("☠️ Risiko Pestisida", use_container_width=True):
        st.session_state.update(
            insects_in=1500, crop_in=0, soil_in=1, season_in=2,
            pest_in=2, doses_in=60, weeks_used_in=45.0, weeks_quit_in=2,
        )
        st.rerun()
    if b4.button("↩️ Reset Median", use_container_width=True):
        st.session_state.update(defaults)
        st.rerun()

    view_mode = st.radio(
        "Tampilan Hasil:",
        ["Ensemble Utama + Tabel Perbandingan", "Bandingkan Semua Kartu Model (2×2)"],
        horizontal=True,
    )

    with st.form("single_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.number_input(
                "Estimasi Jumlah Serangga / m² (Estimated_Insects_Count)",
                min_value=0, max_value=10000, step=10, key="insects_in",
            )
            st.selectbox(
                "Jenis Tanaman (Crop_Type)",
                options=[0, 1], format_func=lambda x: CROP_MAP[x], key="crop_in",
            )
            st.selectbox(
                "Jenis Tanah (Soil_Type)",
                options=[0, 1], format_func=lambda x: SOIL_MAP[x], key="soil_in",
            )
            st.selectbox(
                "Musim (Season)",
                options=[1, 2, 3], format_func=lambda x: SEASON_MAP[x], key="season_in",
            )
        with col2:
            st.selectbox(
                "Kategori Pestisida (Pesticide_Use_Category)",
                options=[1, 2, 3], format_func=lambda x: PESTICIDE_MAP[x], key="pest_in",
            )
            st.number_input(
                "Jumlah Dosis / Minggu (Number_Doses_Week)",
                min_value=0, max_value=200, step=1, key="doses_in",
            )
            st.number_input(
                "Jumlah Minggu Penggunaan (Number_Weeks_Used)",
                min_value=0.0, max_value=150.0, step=1.0, key="weeks_used_in",
            )
            st.number_input(
                "Jumlah Minggu Berhenti (Number_Weeks_Quit)",
                min_value=0, max_value=150, step=1, key="weeks_quit_in",
            )

        submitted = st.form_submit_button(
            "🚀 Prediksi Status Tanaman", type="primary", use_container_width=True
        )

    if submitted:
        raw_input = pd.DataFrame(
            [
                {
                    "Estimated_Insects_Count": st.session_state["insects_in"],
                    "Crop_Type": st.session_state["crop_in"],
                    "Soil_Type": st.session_state["soil_in"],
                    "Pesticide_Use_Category": st.session_state["pest_in"],
                    "Number_Doses_Week": st.session_state["doses_in"],
                    "Number_Weeks_Used": st.session_state["weeks_used_in"],
                    "Number_Weeks_Quit": st.session_state["weeks_quit_in"],
                    "Season": st.session_state["season_in"],
                }
            ]
        )
        fe_input = engineer_features(raw_input)
        X_proc = artifacts["preprocessor"].transform(fe_input)
        preds_dict = predict_all_models(X_proc, artifacts, use_balanced=use_balanced)

        st.divider()
        # Ringkasan fitur rekayasa yang dihitung otomatis
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Doses (Rekayasa)", f"{fe_input['Total_Doses'].iloc[0]:.0f}")
        m2.metric("Insects / Dose", f"{fe_input['Insects_per_Dose'].iloc[0]:.1f}")
        m3.metric("Active Exposure Ratio", f"{fe_input['Active_Exposure_Ratio'].iloc[0]:.2f}")
        m4.metric("Insects Log", f"{fe_input['Insects_Log'].iloc[0]:.2f}")

        if view_mode.startswith("Ensemble"):
            ens_probs = preds_dict["Ensemble"][0]
            ens_class = render_prediction_card(
                f"Soft-Voting Ensemble ({'Macro-F1 Tuned' if use_balanced else 'Standar'})",
                ens_probs,
                is_adjusted=use_balanced,
                show_rec=True,
            )
            st.subheader("Perbandingan Keputusan Antar Model")
            comp_rows = []
            for mname, p_arr in preds_dict.items():
                p = p_arr[0]
                c = int(np.argmax(p))
                comp_rows.append(
                    {
                        "Model": mname,
                        "Prediksi": CLASS_LABELS[c],
                        "Sehat (%)": round(float(p[0]) * 100, 2),
                        "Lain/Hama (%)": round(float(p[1]) * 100, 2),
                        "Pestisida (%)": round(float(p[2]) * 100, 2),
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
        else:
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                ens_class = render_prediction_card(
                    f"Soft-Voting Ensemble ({'Macro-F1' if use_balanced else 'Standar'})",
                    preds_dict["Ensemble"][0],
                    is_adjusted=use_balanced,
                )
            with r1c2:
                render_prediction_card("XGBoost Tuned", preds_dict["XGBoost Tuned"][0], show_rec=False)
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                render_prediction_card("FNN (Keras)", preds_dict["FNN (Keras)"][0], show_rec=False)
            with r2c2:
                render_prediction_card("HistGradientBoosting", preds_dict["HistGB"][0], show_rec=False)

        # Simpan ke riwayat sesi
        ep = preds_dict["Ensemble"][0]
        st.session_state["pred_history"].insert(
            0,
            {
                "Serangga": st.session_state["insects_in"],
                "Pest_Cat": st.session_state["pest_in"],
                "Dosis/Mgg": st.session_state["doses_in"],
                "Mgg_Pakai": st.session_state["weeks_used_in"],
                "Mgg_Stop": st.session_state["weeks_quit_in"],
                "Mode": "Sensitif" if use_balanced else "Standar",
                "Prediksi Ensemble": CLASS_LABELS[ens_class],
                "Skor (%)": round(float(ep[ens_class]) * 100, 2),
            },
        )
        st.session_state["pred_history"] = st.session_state["pred_history"][:20]

    if st.session_state["pred_history"]:
        st.divider()
        hc1, hc2 = st.columns([4, 1])
        hc1.subheader("Riwayat Prediksi Sesi Ini")
        if hc2.button("Hapus Riwayat", use_container_width=True):
            st.session_state["pred_history"] = []
            st.rerun()
        hist_df = pd.DataFrame(st.session_state["pred_history"])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

# ==============================
# HALAMAN 3: Prediksi Batch CSV
# ==============================
elif page == "Prediksi Batch (CSV)":
    render_hero(
        "📂 Prediksi Batch (CSV)",
        "Unggah dataset uji seperti test_pFkWwen.csv untuk memprediksi puluhan ribu baris sekaligus.",
        ["Auto Feature Engineering", "Filter Status", "Export CSV"],
    )

    sample_template = pd.DataFrame(
        [
            {
                "Estimated_Insects_Count": 400, "Crop_Type": 1, "Soil_Type": 0,
                "Pesticide_Use_Category": 3, "Number_Doses_Week": 20,
                "Number_Weeks_Used": 15, "Number_Weeks_Quit": 0, "Season": 2,
            },
            {
                "Estimated_Insects_Count": 2200, "Crop_Type": 0, "Soil_Type": 0,
                "Pesticide_Use_Category": 1, "Number_Doses_Week": 0,
                "Number_Weeks_Used": np.nan, "Number_Weeks_Quit": 0, "Season": 2,
            },
        ]
    )
    st.download_button(
        "⬇️ Unduh Template CSV (Contoh 2 Baris)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="template_crop_damage.csv",
        mime="text/csv",
    )

    batch_model = st.selectbox(
        "Model untuk Prediksi Batch:",
        ["Ensemble", "XGBoost Tuned", "FNN (Keras)", "HistGB"],
    )
    uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in REQUIRED_RAW_COLS if c not in raw_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_cols)}")
            st.stop()

        st.info(f"Terbaca **{len(raw_df):,}** baris data siap diprediksi.".replace(",", "."))
        if st.button("🚀 Jalankan Prediksi Batch", type="primary"):
            with st.spinner("Menghitung fitur rekayasa dan prediksi..."):
                fe_df = engineer_features(raw_df[REQUIRED_RAW_COLS])
                X_batch = artifacts["preprocessor"].transform(fe_df)
                preds_dict = predict_all_models(X_batch, artifacts, use_balanced=use_balanced)
                probs = preds_dict[batch_model]
                preds = np.argmax(probs, axis=1)

                res_df = raw_df.copy()
                res_df["Prediksi_Kelas"] = preds
                res_df["Prediksi_Label"] = [CLASS_LABELS[int(p)] for p in preds]
                res_df["Prob_Sehat"] = np.round(probs[:, 0], 4)
                res_df["Prob_Lain_Hama"] = np.round(probs[:, 1], 4)
                res_df["Prob_Pestisida"] = np.round(probs[:, 2], 4)
                st.session_state["batch_result"] = res_df

    if "batch_result" in st.session_state:
        res_df = st.session_state["batch_result"]
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Diprediksi Sehat (0)", f"{int((res_df['Prediksi_Kelas'] == 0).sum()):,}".replace(",", "."))
        c2.metric("Penyebab Lain / Hama (1)", f"{int((res_df['Prediksi_Kelas'] == 1).sum()):,}".replace(",", "."))
        c3.metric("Akibat Pestisida (2)", f"{int((res_df['Prediksi_Kelas'] == 2).sum()):,}".replace(",", "."))

        sum_df = (
            res_df["Prediksi_Label"]
            .value_counts()
            .reset_index()
            .rename(columns={"Prediksi_Label": "Status", "count": "Jumlah"})
        )
        fig_sum = px.bar(
            sum_df,
            x="Status",
            y="Jumlah",
            color="Status",
            color_discrete_map=CLASS_COLORS,
            text="Jumlah",
        )
        fig_sum.update_layout(showlegend=False)
        clean_plotly_layout(fig_sum, 300)
        st.plotly_chart(fig_sum, use_container_width=True)

        selected_filter = st.multiselect(
            "Filter berdasarkan status prediksi:",
            options=[CLASS_LABELS[i] for i in [0, 1, 2]],
            default=[CLASS_LABELS[i] for i in [0, 1, 2]],
        )
        filtered = res_df[res_df["Prediksi_Label"].isin(selected_filter)]
        st.dataframe(filtered.head(150), use_container_width=True)

        st.download_button(
            "⬇️ Unduh Seluruh Hasil Prediksi (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_ensemble_crop_damage.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ==============================
# HALAMAN 4: Performa & Tuning Model
# ==============================
else:
    render_hero(
        "📊 Performa, Tuning & Perbandingan Model",
        f"Evaluasi menyeluruh pada {info['test_rows']:,} baris data uji asli (distribusi tidak diseimbangkan).".replace(",", "."),
        ["Baseline vs Tuned", "SLSQP Soft-Voting", "Macro-F1 Calibration"],
    )

    keys_order = [
        "baseline_xgb",
        "xgboost_tuned",
        "fnn",
        "histgb",
        "ensemble_standard",
        "ensemble_balanced",
    ]
    comp_rows = [
        {
            "Model": models_eval[k]["display_name"],
            "Accuracy": models_eval[k]["accuracy"],
            "Precision (Macro)": models_eval[k]["precision_macro"],
            "Recall (Macro)": models_eval[k]["recall_macro"],
            "F1 (Macro)": models_eval[k]["f1_macro"],
            "F1 (Weighted)": models_eval[k]["f1_weighted"],
        }
        for k in keys_order
    ]
    comp_df = pd.DataFrame(comp_rows)
    num_cols = [c for c in comp_df.columns if c != "Model"]

    st.subheader("Tabel Perbandingan Metrik Evaluasi")
    styled_comp = comp_df.style.format({c: "{:.4f}" for c in num_cols}).highlight_max(
        subset=num_cols,
        props="background-color: #bbf7d0; color: #14532d; font-weight: 700;",
    )
    st.dataframe(styled_comp, use_container_width=True, hide_index=True)

    melted = comp_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "F1 (Macro)", "F1 (Weighted)", "Recall (Macro)"],
        var_name="Metrik",
        value_name="Skor",
    )
    fig_comp = px.bar(
        melted,
        x="Model",
        y="Skor",
        color="Metrik",
        barmode="group",
        range_y=[0, 1.0],
        title="Visualisasi Perbandingan Metrik Antar Model",
    )
    clean_plotly_layout(fig_comp, 380)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("Confusion Matrix Interaktif")
    cm_choice = st.multiselect(
        "Pilih model untuk dibandingkan (maksimal 2 side-by-side disarankan):",
        options=keys_order,
        default=["ensemble_standard", "ensemble_balanced"],
        format_func=lambda k: models_eval[k]["display_name"],
    )
    if cm_choice:
        cols = st.columns(min(len(cm_choice), 2))
        for i, key in enumerate(cm_choice):
            with cols[i % 2]:
                cm_arr = np.array(models_eval[key]["confusion_matrix"])
                fig_cm = px.imshow(
                    cm_arr,
                    text_auto=True,
                    x=SHORT_LABELS,
                    y=SHORT_LABELS,
                    color_continuous_scale="Greens",
                    labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                    title=models_eval[key]["display_name"],
                )
                clean_plotly_layout(fig_cm, 340)
                st.plotly_chart(fig_cm, use_container_width=True)

    tab_fnn, tab_xgb, tab_tune, tab_rep = st.tabs(
        [
            "Learning Curve FNN",
            "Feature Importance XGBoost",
            "Detail Tuning & Bobot Ensemble",
            "Classification Report",
        ]
    )

    with tab_fnn:
        hist = eval_data["fnn_history"]
        epochs = list(range(1, len(hist["loss"]) + 1))
        lc1, lc2 = st.columns(2)
        with lc1:
            fig_loss = px.line(
                pd.DataFrame({"Epoch": epochs, "Train Loss": hist["loss"], "Val Loss": hist["val_loss"]}),
                x="Epoch", y=["Train Loss", "Val Loss"], title="Loss FNN per Epoch",
            )
            clean_plotly_layout(fig_loss, 330)
            st.plotly_chart(fig_loss, use_container_width=True)
        with lc2:
            fig_acc = px.line(
                pd.DataFrame({"Epoch": epochs, "Train Acc": hist["accuracy"], "Val Acc": hist["val_accuracy"]}),
                x="Epoch", y=["Train Acc", "Val Acc"], title="Accuracy FNN per Epoch",
            )
            clean_plotly_layout(fig_acc, 330)
            st.plotly_chart(fig_acc, use_container_width=True)

    with tab_xgb:
        fi_df = (
            pd.DataFrame(eval_data["xgb_feature_importance"])
            .head(15)
            .sort_values("importance", ascending=True)
        )
        fig_fi = px.bar(
            fi_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Top 15 Kontribusi Fitur (XGBoost Tuned)",
            color="importance",
            color_continuous_scale="Tealgrn",
        )
        fig_fi.update_layout(showlegend=False)
        clean_plotly_layout(fig_fi, 440)
        st.plotly_chart(fig_fi, use_container_width=True)

    with tab_tune:
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Kandidat Hyperparameter XGBoost (Validation Set)**")
            cand_rows = [
                {
                    "Kandidat": c["kandidat"],
                    "depth": c["params"]["max_depth"],
                    "lr": c["params"]["learning_rate"],
                    "reg_lambda": c["params"]["reg_lambda"],
                    "best_iter": c["best_iteration"],
                    "Val LogLoss": c["val_log_loss"],
                    "Val Macro F1": c["val_macro_f1"],
                }
                for c in tuning["xgb_candidates"]
            ]
            st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)
        with t2:
            st.markdown("**Bobot Soft-Voting Ensemble (SLSQP)**")
            st.json(weights)
            st.markdown("**Multiplier Kelas Optimal (Macro F1 pada Validation Set)**")
            st.json(
                {
                    "0: Sehat": mults[0],
                    "1: Penyebab Lain / Hama": mults[1],
                    "2: Pestisida": mults[2],
                }
            )

    with tab_rep:
        sel_rep = st.selectbox(
            "Pilih model:",
            options=keys_order,
            index=4,
            format_func=lambda k: models_eval[k]["display_name"],
        )
        rep_df = pd.DataFrame(models_eval[sel_rep]["classification_report"]).T.round(4)
        st.dataframe(rep_df, use_container_width=True)
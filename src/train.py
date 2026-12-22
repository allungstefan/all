import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from tensorflow import keras
from tensorflow.keras import callbacks, layers
from xgboost import XGBClassifier

# ==============================
# Konfigurasi & Reproducibility
# ==============================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
MODEL_DIR = SRC_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_DATA_PATHS = [
    SRC_DIR / "crop_damage.csv",
    BASE_DIR / "data" / "train_yaOffsB.csv",
    BASE_DIR / "data" / "crop_damage.csv",
]
DATA_PATH = next((p for p in CANDIDATE_DATA_PATHS if p.is_file()), CANDIDATE_DATA_PATHS[0])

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


# ==============================
# Pra-pemrosesan & Feature Engineering
# ==============================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transformasi deterministik bebas data leakage (identik di train.py & app.py)."""
    out = pd.DataFrame(index=df.index)

    insects = pd.to_numeric(df["Estimated_Insects_Count"], errors="coerce").astype(float)
    doses = pd.to_numeric(df["Number_Doses_Week"], errors="coerce").astype(float)
    weeks_used = pd.to_numeric(df["Number_Weeks_Used"], errors="coerce").astype(float)
    weeks_quit = pd.to_numeric(df["Number_Weeks_Quit"], errors="coerce").astype(float)
    pest_cat = pd.to_numeric(df["Pesticide_Use_Category"], errors="coerce").astype(float)

    # Tandai nilai kosong asli sebelum imputasi aturan domain
    weeks_missing_flag = weeks_used.isna().astype(float)

    # Jika kategori pestisida 1 (Tidak pernah) dan minggu pakai kosong -> isi 0.0
    mask_never = (pest_cat == 1.0) & weeks_used.isna()
    weeks_used = weeks_used.where(~mask_never, 0.0)

    # Jika kategori 2/3 masih NaN, biarkan NaN agar diimputasi median data TRAIN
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


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def build_fnn(input_dim: int, num_classes: int = 3) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(
                192,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(1e-4),
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.30),
            layers.Dense(
                96,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(1e-4),
            ),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Dense(48, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ==============================
# Utilitas Ensemble & Evaluasi
# ==============================
def apply_multipliers(probs: np.ndarray, mults: list[float]) -> np.ndarray:
    scaled = probs * np.asarray(mults, dtype=float)
    denom = np.clip(scaled.sum(axis=-1, keepdims=True), 1e-12, None)
    return scaled / denom


def optimize_ensemble_weights(
    probs_list: list[np.ndarray], y_val: np.ndarray
) -> list[float]:
    n = len(probs_list)

    def objective(weights):
        blend = sum(w * p for w, p in zip(weights, probs_list))
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        blend = blend / blend.sum(axis=1, keepdims=True)
        return log_loss(y_val, blend, labels=[0, 1, 2])

    init = np.array([0.50, 0.25, 0.25], dtype=float)
    bounds = [(0.0, 1.0)] * n
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(
        objective,
        init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-7, "maxiter": 200},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.maximum(res.x, 0.0)
        w = w / w.sum()
        return [float(x) for x in w]
    return [float(x) for x in init]


def optimize_class_multipliers(
    val_probs: np.ndarray, y_val: np.ndarray
) -> list[float]:
    """Mencari multiplier [1.0, a1, a2] di validation set untuk memaksimalkan Macro F1."""
    best_score = -1.0
    best_m = (1.0, 1.0)

    # Tahap kasar
    for a1 in np.linspace(1.0, 3.0, 11):
        for a2 in np.linspace(1.0, 6.0, 21):
            preds = np.argmax(val_probs * np.array([1.0, a1, a2]), axis=1)
            score = f1_score(y_val, preds, average="macro", zero_division=0)
            if score > best_score:
                best_score = score
                best_m = (float(a1), float(a2))

    # Tahap halus di sekitar titik terbaik
    c1, c2 = best_m
    for a1 in np.arange(max(1.0, c1 - 0.3), c1 + 0.31, 0.05):
        for a2 in np.arange(max(1.0, c2 - 0.6), c2 + 0.61, 0.10):
            preds = np.argmax(val_probs * np.array([1.0, a1, a2]), axis=1)
            score = f1_score(y_val, preds, average="macro", zero_division=0)
            if score > best_score:
                best_score = score
                best_m = (float(a1), float(a2))

    return [1.0, round(best_m[0], 3), round(best_m[1], 3)]


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, display_name: str) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_LABELS[i] for i in [0, 1, 2]],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    result = {
        "display_name": display_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": cm,
        "classification_report": report,
    }
    print(f"\n--- {display_name} ---")
    print(
        f"Accuracy: {result['accuracy']:.4f} | "
        f"Macro F1: {result['f1_macro']:.4f} | "
        f"Weighted F1: {result['f1_weighted']:.4f} | "
        f"Macro Recall: {result['recall_macro']:.4f}"
    )
    return result


# ==============================
# Pembuatan Grafik PNG (Dokumentasi & README)
# ==============================
def save_charts(
    df_raw: pd.DataFrame,
    models_eval: dict,
    history_dict: dict,
    fi_list: list[dict],
) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Distribusi Kelas
    fig, ax = plt.subplots(figsize=(7, 4.2))
    counts = df_raw["Crop_Damage"].astype(int).value_counts().sort_index()
    colors = ["#2e7d32", "#ef6c00", "#c62828"]
    bars = ax.bar(
        [f"{i}: {CLASS_LABELS[i]}" for i in counts.index],
        counts.values,
        color=colors,
    )
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({val / total * 100:.2f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Distribusi Kelas Target (Crop_Damage)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Jumlah Sampel")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "distribusi_kelas.png", dpi=150)
    plt.close(fig)

    # 2. Perbandingan Metrik Semua Model
    keys_order = [
        "baseline_xgb",
        "xgboost_tuned",
        "fnn",
        "histgb",
        "ensemble_standard",
        "ensemble_balanced",
    ]
    rows = []
    for k in keys_order:
        m = models_eval[k]
        rows.append(
            {
                "Model": m["display_name"],
                "Accuracy": m["accuracy"],
                "Macro F1": m["f1_macro"],
                "Weighted F1": m["f1_weighted"],
                "Macro Recall": m["recall_macro"],
            }
        )
    comp_df = pd.DataFrame(rows).melt(
        id_vars="Model", var_name="Metrik", value_name="Skor"
    )
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=comp_df, x="Model", y="Skor", hue="Metrik", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Perbandingan Performa Model (Test Set Asli)", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "perbandingan_metrik.png", dpi=150)
    plt.close(fig)

    # 3. Confusion Matrix 2x2
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    cm_specs = [
        ("xgboost_tuned", "Blues"),
        ("fnn", "Greens"),
        ("ensemble_standard", "Teal" if False else "PuBuGn"),
        ("ensemble_balanced", "Oranges"),
    ]
    for ax, (key, cmap) in zip(axes.flat, cm_specs):
        cm_arr = np.array(models_eval[key]["confusion_matrix"])
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=SHORT_LABELS,
            yticklabels=SHORT_LABELS,
            ax=ax,
        )
        ax.set_title(models_eval[key]["display_name"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    fig.suptitle("Confusion Matrix pada Data Uji", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 4. Learning Curve FNN
    epochs = list(range(1, len(history_dict["loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2)
    ax1.plot(epochs, history_dict["val_loss"], label="Val Loss", linewidth=2)
    ax1.set_title("Loss FNN per Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, history_dict["accuracy"], label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", linewidth=2)
    ax2.set_title("Accuracy FNN per Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "kurva_training_fnn.png", dpi=150)
    plt.close(fig)

    # 5. Feature Importance XGBoost Tuned
    top_fi = pd.DataFrame(fi_list).head(15).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top_fi["feature"], top_fi["importance"], color="#15803d")
    ax.set_title("Top 15 Feature Importance (XGBoost Tuned)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score (Gain/Weight)")
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "feature_importance_xgb.png", dpi=150)
    plt.close(fig)


# ==============================
# Pipeline Utama
# ==============================
def main() -> None:
    print("=" * 68)
    print("UPGRADED PIPELINE: Feature Engineering + Tuning + Ensemble")
    print("=" * 68)
    print(f"TensorFlow : {tf.__version__}")
    print(f"DATA_PATH  : {DATA_PATH}")
    print(f"MODEL_DIR  : {MODEL_DIR}")

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {DATA_PATH}. "
            "Pastikan file crop_damage.csv ada di src/ atau train_yaOffsB.csv ada di data/."
        )

    print("\n[1/7] Memuat dan memvalidasi dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Crop_Damage"]).copy()
    missing_cols = [c for c in REQUIRED_RAW_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib hilang di dataset: {missing_cols}")

    raw_missing_weeks = int(df["Number_Weeks_Used"].isna().sum())
    y = df["Crop_Damage"].astype(int)
    assert sorted(y.unique().tolist()) == [0, 1, 2], "Target Crop_Damage harus 0, 1, 2."

    X_raw = df[REQUIRED_RAW_COLS].copy()

    # Stratified split: Test 15% (~13.329 baris), sisanya Train/Val (85%)
    X_train_full_raw, X_test_raw, y_train_full, y_test = train_test_split(
        X_raw, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_full_raw,
        y_train_full,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )
    print(
        f"Total: {len(df):,} | Train: {len(X_train_raw):,} | "
        f"Val: {len(X_val_raw):,} | Test: {len(X_test_raw):,}".replace(",", ".")
    )

    # ---------------------------------------------------------
    # BASELINE MODEL (Tanpa Feature Engineering & Balanced Weight)
    # ---------------------------------------------------------
    print("\n[2/7] Melatih Baseline XGBoost (pembanding sebelum peningkatan)...")
    base_prep = build_preprocessor(RAW_NUM_COLS, RAW_CAT_COLS)
    X_tr_base = base_prep.fit_transform(X_train_raw)
    X_te_base = base_prep.transform(X_test_raw)
    w_balanced = compute_sample_weight("balanced", y_train.values)

    baseline_xgb = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.10,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    baseline_xgb.fit(X_tr_base, y_train.values, sample_weight=w_balanced, verbose=False)
    baseline_pred = baseline_xgb.predict(X_te_base)

    # ---------------------------------------------------------
    # FEATURE ENGINEERING & PREPROCESSOR UTAMA
    # ---------------------------------------------------------
    print("\n[3/7] Menjalankan Feature Engineering & fit preprocessor (bebas leakage)...")
    X_train_fe = engineer_features(X_train_raw)
    X_val_fe = engineer_features(X_val_raw)
    X_test_fe = engineer_features(X_test_raw)

    preprocessor = build_preprocessor(ENGINEERED_NUM_COLS, RAW_CAT_COLS)
    X_train_proc = preprocessor.fit_transform(X_train_fe)
    X_val_proc = preprocessor.transform(X_val_fe)
    X_test_proc = preprocessor.transform(X_test_fe)

    raw_feat_names = preprocessor.get_feature_names_out().tolist()
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in raw_feat_names]
    print(f"Fitur asli: {len(REQUIRED_RAW_COLS)} -> Terproses: {X_train_proc.shape[1]}")

    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")

    # ---------------------------------------------------------
    # MODEL 1: XGBoost Tuned (Seleksi di Validation Set)
    # ---------------------------------------------------------
    print("\n[4/7] Hyperparameter Tuning XGBoost pada validation set...")
    candidates = [
        {
            "max_depth": 4,
            "learning_rate": 0.05,
            "min_child_weight": 3,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.5,
        },
        {
            "max_depth": 5,
            "learning_rate": 0.04,
            "min_child_weight": 5,
            "subsample": 0.80,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.3,
            "reg_lambda": 2.0,
        },
        {
            "max_depth": 6,
            "learning_rate": 0.03,
            "min_child_weight": 8,
            "subsample": 0.80,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
        },
        {
            "max_depth": 7,
            "learning_rate": 0.03,
            "min_child_weight": 10,
            "subsample": 0.80,
            "colsample_bytree": 0.70,
            "reg_alpha": 1.0,
            "reg_lambda": 4.0,
        },
    ]

    best_xgb = None
    best_xgb_loss = float("inf")
    best_xgb_params = None
    candidate_logs = []

    for idx, params in enumerate(candidates, start=1):
        model = XGBClassifier(
            n_estimators=900,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            early_stopping_rounds=40,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
        model.fit(
            X_train_proc,
            y_train.values,
            eval_set=[(X_val_proc, y_val.values)],
            verbose=False,
        )
        val_p = model.predict_proba(X_val_proc)
        vloss = float(log_loss(y_val.values, val_p, labels=[0, 1, 2]))
        vf1 = float(f1_score(y_val.values, np.argmax(val_p, axis=1), average="macro"))
        best_iter = int(getattr(model, "best_iteration", 0))
        candidate_logs.append(
            {
                "kandidat": f"Config {idx}",
                "params": params,
                "best_iteration": best_iter,
                "val_log_loss": round(vloss, 5),
                "val_macro_f1": round(vf1, 5),
            }
        )
        print(
            f"  Config {idx} | depth={params['max_depth']} lr={params['learning_rate']} "
            f"| best_iter={best_iter} | val_logloss={vloss:.5f} | val_macro_f1={vf1:.4f}"
        )
        if vloss < best_xgb_loss:
            best_xgb_loss = vloss
            best_xgb = model
            best_xgb_params = {**params, "best_iteration": best_iter}

    best_xgb.save_model(str(MODEL_DIR / "xgb_model.json"))
    val_xgb_proba = best_xgb.predict_proba(X_val_proc)
    test_xgb_proba = best_xgb.predict_proba(X_test_proc)

    fi_list = sorted(
        [
            {"feature": fname, "importance": float(imp)}
            for fname, imp in zip(feat_names, best_xgb.feature_importances_)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    # ---------------------------------------------------------
    # MODEL 2: Feedforward Neural Network (Keras)
    # ---------------------------------------------------------
    print("\n[5/7] Melatih Feedforward Neural Network (FNN)...")
    fnn_model = build_fnn(input_dim=X_train_proc.shape[1], num_classes=3)
    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
    ]
    history = fnn_model.fit(
        X_train_proc,
        y_train.values,
        validation_data=(X_val_proc, y_val.values),
        epochs=45,
        batch_size=256,
        callbacks=cb_list,
        verbose=1,
    )
    fnn_model.save(str(MODEL_DIR / "fnn_model.keras"))
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    val_fnn_proba = fnn_model.predict(X_val_proc, batch_size=1024, verbose=0)
    test_fnn_proba = fnn_model.predict(X_test_proc, batch_size=1024, verbose=0)

    # ---------------------------------------------------------
    # MODEL 3: HistGradientBoostingClassifier (scikit-learn)
    # ---------------------------------------------------------
    print("\n[6/7] Melatih HistGradientBoostingClassifier & Optimasi Ensemble...")
    hgb_model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=30,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=RANDOM_STATE,
    )
    hgb_model.fit(X_train_proc, y_train.values)
    joblib.dump(hgb_model, MODEL_DIR / "hgb_model.pkl")

    val_hgb_proba = hgb_model.predict_proba(X_val_proc)
    test_hgb_proba = hgb_model.predict_proba(X_test_proc)

    # Optimasi bobot Soft-Voting Ensemble pada Validation Set
    w_xgb, w_fnn, w_hgb = optimize_ensemble_weights(
        [val_xgb_proba, val_fnn_proba, val_hgb_proba], y_val.values
    )
    print(f"  Bobot Ensemble optimal -> XGB: {w_xgb:.3f} | FNN: {w_fnn:.3f} | HistGB: {w_hgb:.3f}")

    val_ens_proba = w_xgb * val_xgb_proba + w_fnn * val_fnn_proba + w_hgb * val_hgb_proba
    test_ens_proba = w_xgb * test_xgb_proba + w_fnn * test_fnn_proba + w_hgb * test_hgb_proba

    # Optimasi multiplier kelas untuk Macro F1 pada Validation Set
    class_multipliers = optimize_class_multipliers(val_ens_proba, y_val.values)
    print(f"  Multiplier Macro-F1 (Val) -> {class_multipliers}")

    # ---------------------------------------------------------
    # EVALUASI AKHIR PADA TEST SET ASLI
    # ---------------------------------------------------------
    print("\n[7/7] Evaluasi akhir pada data uji & menyimpan artefak...")
    models_eval = {
        "baseline_xgb": evaluate_model(
            y_test.values, baseline_pred, "Baseline XGBoost (Balanced)"
        ),
        "xgboost_tuned": evaluate_model(
            y_test.values, np.argmax(test_xgb_proba, axis=1), "XGBoost Tuned"
        ),
        "fnn": evaluate_model(
            y_test.values, np.argmax(test_fnn_proba, axis=1), "FNN (Keras)"
        ),
        "histgb": evaluate_model(
            y_test.values, np.argmax(test_hgb_proba, axis=1), "HistGradientBoosting"
        ),
        "ensemble_standard": evaluate_model(
            y_test.values, np.argmax(test_ens_proba, axis=1), "Ensemble (Standar)"
        ),
        "ensemble_balanced": evaluate_model(
            y_test.values,
            np.argmax(apply_multipliers(test_ens_proba, class_multipliers), axis=1),
            "Ensemble (Macro-F1 Tuned)",
        ),
    }

    # Simpan ringkasan EDA untuk Beranda Streamlit
    pest_grp = (
        df.groupby(["Pesticide_Use_Category", "Crop_Damage"])
        .size()
        .reset_index(name="count")
    )
    damage_by_pesticide = [
        {
            "pesticide_cat": int(r["Pesticide_Use_Category"]),
            "crop_damage": int(r["Crop_Damage"]),
            "count": int(r["count"]),
        }
        for _, r in pest_grp.iterrows()
    ]

    season_grp = (
        df.groupby(["Season", "Crop_Damage"]).size().reset_index(name="count")
    )
    damage_by_season = [
        {
            "season": int(r["Season"]),
            "crop_damage": int(r["Crop_Damage"]),
            "count": int(r["count"]),
        }
        for _, r in season_grp.iterrows()
    ]

    numeric_ranges = {
        col: {
            "min": float(pd.to_numeric(X_raw[col], errors="coerce").min()),
            "max": float(pd.to_numeric(X_raw[col], errors="coerce").max()),
            "median": float(pd.to_numeric(X_raw[col], errors="coerce").median()),
        }
        for col in RAW_NUM_COLS
    }

    payload = {
        "dataset_info": {
            "dataset_file": DATA_PATH.name,
            "dataset_rows": int(len(df)),
            "train_rows": int(len(X_train_raw)),
            "val_rows": int(len(X_val_raw)),
            "test_rows": int(len(X_test_raw)),
            "missing_weeks_used_raw": raw_missing_weeks,
            "raw_features_count": len(REQUIRED_RAW_COLS),
            "engineered_features_count": len(ENGINEERED_NUM_COLS) + len(RAW_CAT_COLS),
            "processed_features_count": int(X_train_proc.shape[1]),
            "feature_names_out": feat_names,
            "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
            "class_distribution": {
                str(k): int(v) for k, v in y.value_counts().sort_index().items()
            },
            "numeric_ranges": numeric_ranges,
            "insects_by_crop": {
                str(int(k)): int(v)
                for k, v in df.groupby("Crop_Type")["Estimated_Insects_Count"]
                .sum()
                .items()
            },
            "damage_by_pesticide": damage_by_pesticide,
            "damage_by_season": damage_by_season,
        },
        "tuning": {
            "xgb_candidates": candidate_logs,
            "best_xgb_params": best_xgb_params,
            "ensemble_weights": {
                "xgboost": round(w_xgb, 4),
                "fnn": round(w_fnn, 4),
                "histgb": round(w_hgb, 4),
            },
            "class_multipliers": class_multipliers,
        },
        "models": models_eval,
        "fnn_history": history_dict,
        "xgb_feature_importance": fi_list,
    }

    with open(MODEL_DIR / "hasil_evaluasi.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    save_charts(df, models_eval, history_dict, fi_list)

    print("\n" + "=" * 68)
    print(f"SELESAI! Semua artefak tersimpan di: {MODEL_DIR}")
    for fp in sorted(MODEL_DIR.iterdir()):
        if fp.is_file():
            print(f" - {fp.name} ({fp.stat().st_size / 1024:.1f} KB)")
    print("=" * 68)
    print("Langkah berikutnya: jalankan 'pdm run app'")


if __name__ == "__main__":
    main()
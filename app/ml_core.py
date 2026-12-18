"""Core ML pipeline definitions, color theory scoring, dataset generation, and model training."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OCCASIONS: list[str] = [
    "Formal Meeting",
    "Business Casual",
    "Casual / Daily",
    "Party / Night Out",
    "Traditional / Festive",
]

VISUAL_FEATURES: list[str] = [
    "upper_hue",
    "upper_sat",
    "upper_val",
    "lower_hue",
    "lower_sat",
    "lower_val",
    "hue_diff",
    "val_diff",
    "sat_diff",
    "upper_neutrality",
    "lower_neutrality",
    "upper_texture",
    "lower_texture",
    "color_harmony_score",
    "contrast_balance",
    "dark_lower_ratio",
    "silhouette_coverage",
]

RATING_FEATURES: list[str] = [
    "color_harmony_score",
    "contrast_balance",
    "upper_neutrality",
    "lower_neutrality",
    "avg_saturation",
    "sat_diff",
    "avg_texture",
    "dark_lower_ratio",
    "silhouette_coverage",
    "occasion_match_prob",
]


def compute_neutrality(hue: float, sat: float, val: float) -> float:
    """Return a continuous neutrality score in [0, 1] for an HSV color (H: 0-360, S/V: 0-100)."""
    # Low saturation (white, grey, black, cream, silver)
    sat_neutral = max(0.0, 1.0 - (sat / 32.0))
    # Very dark tones (black, charcoal, deep navy)
    dark_neutral = max(0.0, 1.0 - (val / 28.0))
    # Navy / slate blue (hue 200-245, moderate sat, lower val)
    navy_bonus = 0.0
    if 195 <= hue <= 245 and val <= 45 and sat <= 65:
        navy_bonus = 0.65
    # Khaki / beige / brown / camel (hue 20-48, low-to-medium sat)
    earth_bonus = 0.0
    if 18 <= hue <= 48 and sat <= 50 and 25 <= val <= 85:
        earth_bonus = 0.60
    return float(min(1.0, max(sat_neutral, dark_neutral, navy_bonus, earth_bonus)))


def circular_hue_diff(h1: float, h2: float) -> float:
    """Shortest angular distance on the 360-degree color wheel."""
    diff = abs(h1 - h2) % 360.0
    return float(min(diff, 360.0 - diff))


def compute_color_harmony(
    upper_hue: float,
    upper_sat: float,
    upper_val: float,
    lower_hue: float,
    lower_sat: float,
    lower_val: float,
) -> tuple[float, str, float, float]:
    """
    Evaluate color combination harmony on a 0-10 scale.

    Returns:
        (harmony_score, harmony_label, upper_neutrality, lower_neutrality)
    """
    u_neut = compute_neutrality(upper_hue, upper_sat, upper_val)
    l_neut = compute_neutrality(lower_hue, lower_sat, lower_val)
    hue_diff = circular_hue_diff(upper_hue, lower_hue)
    val_diff = abs(upper_val - lower_val)
    sat_diff = abs(upper_sat - lower_sat)

    # Case 1: Both neutrals (classic timeless pairing e.g. white + black/navy/beige)
    if u_neut >= 0.55 and l_neut >= 0.55:
        # Slight penalty if identical mid-tone washed-out gray/beige
        if val_diff < 12 and sat_diff < 10:
            return 7.4, "Tonal Neutral (Low Contrast)", u_neut, l_neut
        return 9.2, "Classic Neutral Pairing", u_neut, l_neut

    # Case 2: One neutral anchor + one accent color
    if u_neut >= 0.55 or l_neut >= 0.55:
        accent_sat = lower_sat if u_neut >= 0.55 else upper_sat
        if accent_sat > 85:
            return 7.8, "Neutral + Bold Accent", u_neut, l_neut
        return 8.8, "Balanced Neutral & Accent", u_neut, l_neut

    # Case 3: Both non-neutral chromatic colors -> check color wheel geometry
    # Monochromatic
    if hue_diff <= 18:
        if val_diff >= 18:
            return 8.3, "Monochromatic Gradient", u_neut, l_neut
        return 6.8, "Flat Monochromatic", u_neut, l_neut

    # Analogous (within ~55 degrees)
    if hue_diff <= 55:
        if upper_sat > 72 and lower_sat > 72:
            return 6.2, "Warm/Cool Analogous (High Saturation)", u_neut, l_neut
        return 7.9, "Analogous Harmony", u_neut, l_neut

    # Complementary (150 - 180 degrees)
    if hue_diff >= 145:
        # Complementary works well when one or both are muted/rich, clashes if both neon
        if upper_sat > 75 and lower_sat > 75:
            return 4.5, "Neon Complementary Clash", u_neut, l_neut
        return 7.6, "Complementary Contrast", u_neut, l_neut

    # Split / Triadic range (56 - 144 degrees)
    if upper_sat > 70 and lower_sat > 70:
        return 3.8, "Clashing High-Saturation Pairing", u_neut, l_neut
    if sat_diff > 35:
        return 6.5, "Soft Contrast Pairing", u_neut, l_neut
    return 5.6, "Uncoordinated Color Mix", u_neut, l_neut


def compute_contrast_balance(upper_val: float, lower_val: float) -> float:
    """Return [0, 1] score peaking at healthy brightness separation (25-60 points)."""
    diff = abs(upper_val - lower_val)
    # Gaussian-like peak around 40
    score = math.exp(-((diff - 40.0) ** 2) / (2 * 28.0 ** 2))
    return float(np.clip(score, 0.15, 1.0))


def build_feature_row(
    upper_hue: float,
    upper_sat: float,
    upper_val: float,
    lower_hue: float,
    lower_sat: float,
    lower_val: float,
    upper_texture: float,
    lower_texture: float,
    silhouette_coverage: float = 0.45,
) -> dict[str, Any]:
    """Build the complete feature dict from upper/lower garment HSV and texture metrics."""
    hue_diff = circular_hue_diff(upper_hue, lower_hue)
    val_diff = abs(upper_val - lower_val)
    sat_diff = abs(upper_sat - lower_sat)
    harmony_score, harmony_label, u_neut, l_neut = compute_color_harmony(
        upper_hue, upper_sat, upper_val, lower_hue, lower_sat, lower_val
    )
    contrast_bal = compute_contrast_balance(upper_val, lower_val)
    dark_lower = 1.0 if lower_val <= upper_val + 5.0 else max(0.2, 1.0 - (lower_val - upper_val) / 80.0)

    return {
        "upper_hue": float(upper_hue),
        "upper_sat": float(upper_sat),
        "upper_val": float(upper_val),
        "lower_hue": float(lower_hue),
        "lower_sat": float(lower_sat),
        "lower_val": float(lower_val),
        "hue_diff": float(hue_diff),
        "val_diff": float(val_diff),
        "sat_diff": float(sat_diff),
        "upper_neutrality": float(u_neut),
        "lower_neutrality": float(l_neut),
        "upper_texture": float(upper_texture),
        "lower_texture": float(lower_texture),
        "color_harmony_score": float(harmony_score),
        "contrast_balance": float(contrast_bal),
        "dark_lower_ratio": float(dark_lower),
        "silhouette_coverage": float(silhouette_coverage),
        "avg_saturation": float((upper_sat + lower_sat) / 2.0),
        "avg_texture": float((upper_texture + lower_texture) / 2.0),
        "harmony_label": harmony_label,
    }


def generate_synthetic_dataset(n_samples: int = 1800, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic, domain-grounded outfit dataset across 5 occasions.

    Each sample simulates realistic HSV colors, neutrality, texture/pattern complexity,
    color harmony, and both occasion label + ground-truth outfit rating (0-10).
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    per_class = n_samples // len(OCCASIONS)

    for occasion in OCCASIONS:
        for _ in range(per_class):
            if occasion == "Formal Meeting":
                # White/light blue/charcoal/navy shirt or blazer + dark charcoal/black/navy trousers
                u_choice = rng.choice(["white", "light_blue", "navy", "charcoal"])
                if u_choice == "white":
                    u_h, u_s, u_v = rng.uniform(0, 360), rng.uniform(2, 12), rng.uniform(82, 97)
                elif u_choice == "light_blue":
                    u_h, u_s, u_v = rng.uniform(195, 225), rng.uniform(15, 35), rng.uniform(70, 92)
                elif u_choice == "navy":
                    u_h, u_s, u_v = rng.uniform(210, 238), rng.uniform(35, 62), rng.uniform(18, 36)
                else:
                    u_h, u_s, u_v = rng.uniform(0, 360), rng.uniform(3, 15), rng.uniform(22, 42)

                l_h, l_s, l_v = rng.uniform(200, 240), rng.uniform(5, 45), rng.uniform(12, 34)
                u_tex = rng.uniform(0.03, 0.18)
                l_tex = rng.uniform(0.02, 0.14)

            elif occasion == "Business Casual":
                # Crisp neutral or soft pastel/olive/burgundy top + chino/khaki/dark denim
                if rng.random() < 0.6:
                    u_h, u_s, u_v = rng.uniform(185, 240), rng.uniform(12, 42), rng.uniform(45, 88)
                else:
                    u_h, u_s, u_v = rng.uniform(0, 360), rng.uniform(10, 48), rng.uniform(35, 82)
                if rng.random() < 0.55:
                    # Khaki / beige / olive chinos
                    l_h, l_s, l_v = rng.uniform(25, 48), rng.uniform(18, 42), rng.uniform(42, 74)
                else:
                    # Dark navy / charcoal slacks
                    l_h, l_s, l_v = rng.uniform(205, 235), rng.uniform(15, 48), rng.uniform(18, 42)
                u_tex = rng.uniform(0.06, 0.28)
                l_tex = rng.uniform(0.05, 0.22)

            elif occasion == "Casual / Daily":
                # T-shirts, hoodies, relaxed colors + denim/joggers/shorts
                u_h, u_s, u_v = rng.uniform(0, 360), rng.uniform(20, 75), rng.uniform(30, 92)
                if rng.random() < 0.65:
                    # Blue denim
                    l_h, l_s, l_v = rng.uniform(200, 230), rng.uniform(30, 62), rng.uniform(28, 58)
                else:
                    l_h, l_s, l_v = rng.uniform(0, 360), rng.uniform(8, 50), rng.uniform(25, 78)
                u_tex = rng.uniform(0.14, 0.48)
                l_tex = rng.uniform(0.10, 0.36)

            elif occasion == "Party / Night Out":
                # Bold darks, jewel tones, metallics, red/emerald/black/sequin textures
                if rng.random() < 0.45:
                    # Sleek dark / black / metallic
                    u_h, u_s, u_v = rng.uniform(0, 360), rng.uniform(8, 35), rng.uniform(10, 32)
                else:
                    # Jewel/bold hues (crimson, emerald, royal blue, purple)
                    u_h = float(rng.choice([rng.uniform(330, 358), rng.uniform(265, 305), rng.uniform(140, 175), rng.uniform(210, 245)]))
                    u_s, u_v = rng.uniform(55, 92), rng.uniform(38, 84)
                l_h, l_s, l_v = rng.uniform(0, 360), rng.uniform(10, 68), rng.uniform(10, 52)
                u_tex = rng.uniform(0.22, 0.65)
                l_tex = rng.uniform(0.12, 0.45)

            else:  # Traditional / Festive
                # Rich warm festive hues (gold, saffron, maroon, teal, magenta) + cream/gold/matching
                u_h = float(rng.choice([rng.uniform(15, 52), rng.uniform(320, 358), rng.uniform(165, 195), rng.uniform(275, 315)]))
                u_s, u_v = rng.uniform(52, 95), rng.uniform(48, 94)
                if rng.random() < 0.55:
                    # Cream / gold / ivory bottom
                    l_h, l_s, l_v = rng.uniform(32, 50), rng.uniform(12, 42), rng.uniform(72, 95)
                else:
                    l_h, l_s, l_v = rng.uniform(0, 360), rng.uniform(38, 85), rng.uniform(35, 85)
                u_tex = rng.uniform(0.28, 0.72)
                l_tex = rng.uniform(0.18, 0.55)

            cov = float(rng.uniform(0.28, 0.72))
            feat = build_feature_row(u_h, u_s, u_v, l_h, l_s, l_v, u_tex, l_tex, cov)
            feat["occasion"] = occasion

            # Simulate target occasion match during training (both matched and mismatched queries)
            if rng.random() < 0.75:
                target_occasion = occasion
                match_prob = float(rng.uniform(0.65, 0.96))
            else:
                other_occasions = [o for o in OCCASIONS if o != occasion]
                target_occasion = str(rng.choice(other_occasions))
                match_prob = float(rng.uniform(0.05, 0.38))

            feat["target_occasion"] = target_occasion
            feat["occasion_match_prob"] = match_prob

            # Ground-truth linear-dominant outfit rating formula (0-10) + realistic human noise
            raw_rating = (
                1.40
                + 0.44 * feat["color_harmony_score"]
                + 1.10 * feat["contrast_balance"]
                + 0.55 * feat["upper_neutrality"]
                + 0.50 * feat["lower_neutrality"]
                - 0.012 * feat["avg_saturation"]
                - 0.006 * feat["sat_diff"]
                - 0.65 * feat["avg_texture"]
                + 0.45 * feat["dark_lower_ratio"]
                + 0.55 * feat["silhouette_coverage"]
                + 2.35 * feat["occasion_match_prob"]
                + rng.normal(0.0, 0.28)
            )
            feat["outfit_rating"] = float(np.clip(raw_rating, 1.0, 9.9))
            rows.append(feat)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def train_and_save_models(base_dir: Path) -> dict[str, Any]:
    """Train Random Forest Classifier & Linear Regression, save models and dataset, and return metrics."""
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset(n_samples=1800, seed=42)
    dataset_path = data_dir / "outfit_dataset.csv"
    df.to_csv(dataset_path, index=False)

    # 1. Random Forest Classifier (Visual Features -> Occasion Style)
    X_cls = df[VISUAL_FEATURES]
    y_cls = df["occasion"]
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_c, y_train_c)
    y_pred_c = rf_model.predict(X_test_c)
    rf_acc = float(accuracy_score(y_test_c, y_pred_c))
    rf_report = classification_report(y_test_c, y_pred_c, output_dict=True)

    # 2. Linear Regression (Rating Features -> Outfit Rating 0-10)
    X_reg = df[RATING_FEATURES]
    y_reg = df["outfit_rating"]
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    lr_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train_r, y_train_r)
    y_pred_r = lr_pipeline.predict(X_test_r)
    lr_r2 = float(r2_score(y_test_r, y_pred_r))
    lr_mae = float(mean_absolute_error(y_test_r, y_pred_r))
    lr_rmse = float(np.sqrt(mean_squared_error(y_test_r, y_pred_r)))

    # Save artifacts
    joblib.dump(rf_model, models_dir / "rf_occasion_classifier.joblib")
    joblib.dump(lr_pipeline, models_dir / "lr_rating_regressor.joblib")

    lr_coefs = dict(
        zip(
            RATING_FEATURES,
            [round(float(c), 4) for c in lr_pipeline.named_steps["regressor"].coef_],
        )
    )
    rf_importances = dict(
        zip(
            VISUAL_FEATURES,
            [round(float(imp), 4) for imp in rf_model.feature_importances_],
        )
    )

    metadata = {
        "n_samples": int(len(df)),
        "occasions": OCCASIONS,
        "visual_features": VISUAL_FEATURES,
        "rating_features": RATING_FEATURES,
        "random_forest": {
            "accuracy": round(rf_acc, 4),
            "n_estimators": 220,
            "feature_importances": rf_importances,
            "classification_report": rf_report,
        },
        "linear_regression": {
            "r2_score": round(lr_r2, 4),
            "mae": round(lr_mae, 4),
            "rmse": round(lr_rmse, 4),
            "intercept": round(float(lr_pipeline.named_steps["regressor"].intercept_), 4),
            "standardized_coefficients": lr_coefs,
        },
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata

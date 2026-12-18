"""ML Inference (Random Forest + Linear Regression) and fashion styling suggestion engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.ml_core import (
    OCCASIONS,
    RATING_FEATURES,
    VISUAL_FEATURES,
    train_and_save_models,
)

OCCASION_GUIDELINES: dict[str, dict[str, Any]] = {
    "Formal Meeting": {
        "ideal_tops": ["Crisp White or Sky Blue dress shirt", "Tailored Navy or Charcoal blazer", "Minimal solid blouse"],
        "ideal_bottoms": ["Charcoal, Black, or Navy tailored trousers", "Structured dark pencil skirt / slacks"],
        "avoid": "Neon or overly saturated tops, heavy graphic prints, distressed denim, or athleisure hoodies.",
        "recommended_palette": [
            {"name": "Crisp White", "hex": "#F4F5F8"},
            {"name": "Navy Blue", "hex": "#1C2C54"},
            {"name": "Charcoal Gray", "hex": "#3A3E46"},
            {"name": "Sky Blue", "hex": "#88BAE4"},
        ],
    },
    "Business Casual": {
        "ideal_tops": ["Oxford button-down", "Solid knit polo or smart sweater", "Structured casual blazer"],
        "ideal_bottoms": ["Khaki / Beige chinos", "Dark-wash clean jeans", "Slate or navy slacks"],
        "avoid": "Loud clubwear, gym shorts, or overly flashy/high-contrast neon combinations.",
        "recommended_palette": [
            {"name": "Beige / Khaki", "hex": "#D0BC98"},
            {"name": "Sky Blue", "hex": "#88BAE4"},
            {"name": "Olive Green", "hex": "#60703A"},
            {"name": "Navy Blue", "hex": "#1C2C54"},
        ],
    },
    "Casual / Daily": {
        "ideal_tops": ["Well-fitted crew-neck tee or henley", "Relaxed denim/flannel overshirt", "Clean hoodie or sweatshirt"],
        "ideal_bottoms": ["Classic blue or black jeans", "Comfortable chinos or relaxed joggers"],
        "avoid": "Overly stiff black-tie formalwear unless intentionally dressed down; clashing multi-neon pieces.",
        "recommended_palette": [
            {"name": "Denim Blue", "hex": "#486C98"},
            {"name": "Ivory / Cream", "hex": "#F0E8D4"},
            {"name": "Sage Green", "hex": "#92A88E"},
            {"name": "Charcoal Gray", "hex": "#3A3E46"},
        ],
    },
    "Party / Night Out": {
        "ideal_tops": ["Sleek jet-black or satin shirt/top", "Jewel-toned statement piece (Emerald, Burgundy, Royal Blue)", "Structured leather or textured jacket"],
        "ideal_bottoms": ["Slim black jeans or tailored dark trousers", "Sleek dark skirt or metallic accent piece"],
        "avoid": "Dull washed-out beige-on-gray office uniforms or baggy daytime sweatpants.",
        "recommended_palette": [
            {"name": "Jet Black", "hex": "#16161A"},
            {"name": "Crimson Red", "hex": "#B22230"},
            {"name": "Emerald Green", "hex": "#1C8856"},
            {"name": "Mustard / Gold", "hex": "#D0A22E"},
        ],
    },
    "Traditional / Festive": {
        "ideal_tops": ["Rich jewel or warm festive kurta/tunic/blouse (Gold, Maroon, Teal, Magenta)", "Embroidered or textured ethnic jacket"],
        "ideal_bottoms": ["Ivory / Cream churidar or palazzo", "Gold-accented or coordinated festive trousers/skirt"],
        "avoid": "Plain dark office grays or casual faded gym/denim wear.",
        "recommended_palette": [
            {"name": "Mustard / Gold", "hex": "#D0A22E"},
            {"name": "Burgundy / Maroon", "hex": "#701C2E"},
            {"name": "Ivory / Cream", "hex": "#F0E8D4"},
            {"name": "Teal", "hex": "#1C7C84"},
        ],
    },
}


class OutfitAdvisorEngine:
    """Loads Random Forest and Linear Regression models and generates outfit evaluations."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        models_dir = base_dir / "models"
        rf_path = models_dir / "rf_occasion_classifier.joblib"
        lr_path = models_dir / "lr_rating_regressor.joblib"
        meta_path = models_dir / "model_metadata.json"

        if not (rf_path.exists() and lr_path.exists() and meta_path.exists()):
            self.metadata = train_and_save_models(base_dir)
        else:
            with meta_path.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.rf_model = joblib.load(rf_path)
        self.lr_model = joblib.load(lr_path)

    def _build_color_feedback(
        self,
        upper: dict[str, Any],
        lower: dict[str, Any],
        features: dict[str, Any],
        target_occasion: str,
    ) -> dict[str, Any]:
        """Generate natural color combination critique and concrete improvement tips."""
        u_name = upper["color_name"]
        l_name = lower["color_name"]
        harmony_score = features["color_harmony_score"]
        harmony_label = features["harmony_label"]
        u_sat = upper["saturation"]
        l_sat = lower["saturation"]
        val_diff = features["val_diff"]

        if harmony_score >= 8.5:
            status = "Excellent Color Combination"
            message = (
                f"Your {u_name} top paired with {l_name} bottoms forms a '{harmony_label}' "
                f"({harmony_score:.1f}/10). The contrast and tonal balance look sharp and intentional."
            )
            tip = "Keep accessories minimal (watch, belt, or shoes matching one of your neutral tones) to preserve the clean look."
        elif harmony_score >= 6.8:
            status = "Good / Okay — Can Be Elevated"
            if val_diff < 15:
                message = (
                    f"This {u_name} + {l_name} combination is okay, but both pieces sit at a very similar brightness level, "
                    f"so the outfit lacks visual separation. This color combination can be better."
                )
                tip = (
                    f"Try adding more light-vs-dark contrast — for example, keep the {u_name} top and swap to "
                    "darker Charcoal/Navy bottoms, or pair with Crisp White/Ivory for cleaner definition."
                )
            elif u_sat > 68 and l_sat > 68:
                message = (
                    f"This {u_name} + {l_name} pairing is okay, though both colors are fairly vivid. "
                    "This color combination can be better with one grounded neutral anchor."
                )
                tip = (
                    f"Keep your {u_name} piece as the hero color and switch the other garment to Jet Black, "
                    "Navy Blue, or Crisp White so the colors don't compete."
                )
            else:
                message = (
                    f"Your {u_name} + {l_name} combination ({harmony_label}) works decently ({harmony_score:.1f}/10), "
                    "though a sharper contrast or neutral anchor could polish it further."
                )
                tip = (
                    f"For '{target_occasion}', pairing one piece with a classic neutral (Navy, Charcoal, or Cream) "
                    "usually elevates the overall harmony score."
                )
        else:
            status = "Color Clash — Improvement Recommended"
            message = (
                f"Right now, {u_name} and {l_name} create a '{harmony_label}' ({harmony_score:.1f}/10). "
                "This color combination can be noticeably better — the two tones compete instead of complementing each other."
            )
            tip = (
                f"Keep whichever garment fits '{target_occasion}' best (for example the {u_name} top) and pair it "
                "with a versatile neutral like Charcoal Gray, Jet Black, Navy Blue, or Beige/Khaki."
            )

        return {
            "status": status,
            "harmony_label": harmony_label,
            "harmony_score": round(float(harmony_score), 1),
            "message": message,
            "improvement_tip": tip,
        }

    def _build_occasion_feedback(
        self,
        target_occasion: str,
        detected_occasion: str,
        target_prob: float,
        detected_prob: float,
        upper: dict[str, Any],
        lower: dict[str, Any],
        features: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate event-appropriateness critique ('shouldn't wear / wear instead')."""
        guide = OCCASION_GUIDELINES[target_occasion]
        u_name = upper["color_name"]
        l_name = lower["color_name"]
        avg_tex = features["avg_texture"]
        avg_sat = features["avg_saturation"]

        if target_occasion == detected_occasion or target_prob >= 0.55:
            verdict = "Great Occasion Fit"
            headline = f"Well-suited for {target_occasion}!"
            should_avoid = "No major dress-code conflicts detected."
            wear_instead = (
                f"Your {u_name} top and {l_name} bottom align nicely with {target_occasion}. "
                f"To refine it even more, consider classic pairings like: {guide['ideal_tops'][0]} with {guide['ideal_bottoms'][0]}."
            )
        elif target_prob >= 0.20 and (detected_prob - target_prob) < 0.20:
            verdict = "Borderline — Tweaks Suggested"
            headline = (
                f"You're dressing for {target_occasion}, and your outfit sits close to {detected_occasion} "
                f"({detected_prob * 100:.0f}% vs {target_prob * 100:.0f}% for {target_occasion})."
            )
            should_avoid = guide["avoid"]
            if target_occasion in ("Formal Meeting", "Business Casual") and (avg_sat > 55 or avg_tex > 0.30):
                wear_instead = (
                    f"For {target_occasion}, tone down bright saturation or busy textures: swap the {u_name} top "
                    f"for a {guide['ideal_tops'][0]} paired with {guide['ideal_bottoms'][0]}."
                )
            else:
                wear_instead = (
                    f"Upgrade toward {target_occasion} by leaning into {guide['ideal_tops'][0]} "
                    f"and {guide['ideal_bottoms'][0]}."
                )
        else:
            verdict = "Occasion Mismatch — Outfit Change Advised"
            strength = "strongly " if detected_prob >= 0.45 else ""
            headline = (
                f"If you are going to a {target_occasion}, you shouldn't wear an outfit that reads {strength}as "
                f"{detected_occasion} ({detected_prob * 100:.0f}% match)."
            )
            should_avoid = (
                f"Current {u_name} + {l_name} combo (saturation {avg_sat:.0f}%, texture {avg_tex:.2f}) "
                f"doesn't match {target_occasion} norms. Avoid: {guide['avoid']}"
            )
            wear_instead = (
                f"Wear this instead for {target_occasion}: {guide['ideal_tops'][0]} or {guide['ideal_tops'][1]}, "
                f"paired with {guide['ideal_bottoms'][0]}."
            )

        return {
            "verdict": verdict,
            "headline": headline,
            "should_avoid": should_avoid,
            "wear_instead": wear_instead,
            "recommended_palette": guide["recommended_palette"],
        }

    def evaluate(self, vision_result: dict[str, Any], target_occasion: str) -> dict[str, Any]:
        """Run Random Forest + Linear Regression on segmented vision features."""
        if target_occasion not in OCCASIONS:
            target_occasion = "Formal Meeting"

        features = vision_result["features"]
        upper = vision_result["upper"]
        lower = vision_result["lower"]

        # 1. Stage 1: Random Forest Classification
        X_cls = pd.DataFrame([{col: features[col] for col in VISUAL_FEATURES}])
        rf_classes = list(self.rf_model.classes_)
        rf_probs_arr = self.rf_model.predict_proba(X_cls)[0]
        rf_probs = {cls: round(float(prob), 4) for cls, prob in zip(rf_classes, rf_probs_arr)}

        detected_occasion = max(rf_probs, key=rf_probs.get)
        detected_prob = rf_probs[detected_occasion]
        target_prob = rf_probs.get(target_occasion, 0.0)

        # 2. Stage 2: Linear Regression Outfit Rating (0 - 10)
        rating_input = {
            "color_harmony_score": features["color_harmony_score"],
            "contrast_balance": features["contrast_balance"],
            "upper_neutrality": features["upper_neutrality"],
            "lower_neutrality": features["lower_neutrality"],
            "avg_saturation": features["avg_saturation"],
            "sat_diff": features["sat_diff"],
            "avg_texture": features["avg_texture"],
            "dark_lower_ratio": features["dark_lower_ratio"],
            "silhouette_coverage": features["silhouette_coverage"],
            "occasion_match_prob": target_prob,
        }
        X_reg = pd.DataFrame([[rating_input[col] for col in RATING_FEATURES]], columns=RATING_FEATURES)
        raw_rating = float(self.lr_model.predict(X_reg)[0])
        outfit_rating = round(float(np.clip(raw_rating, 1.0, 9.9)), 1)

        # Build natural language suggestions
        color_feedback = self._build_color_feedback(upper, lower, features, target_occasion)
        occasion_feedback = self._build_occasion_feedback(
            target_occasion=target_occasion,
            detected_occasion=detected_occasion,
            target_prob=target_prob,
            detected_prob=detected_prob,
            upper=upper,
            lower=lower,
            features=features,
        )

        # Rating tier label
        if outfit_rating >= 8.2:
            rating_tier = "Showstopper / Event-Ready"
        elif outfit_rating >= 6.8:
            rating_tier = "Good — Minor Refinements Possible"
        elif outfit_rating >= 5.2:
            rating_tier = "Average — Needs Styling Tweaks"
        else:
            rating_tier = "Poor Match — Restyle Recommended"

        return {
            "target_occasion": target_occasion,
            "outfit_rating": outfit_rating,
            "rating_tier": rating_tier,
            "random_forest": {
                "detected_occasion": detected_occasion,
                "detected_confidence": round(detected_prob * 100, 1),
                "target_occasion_match": round(target_prob * 100, 1),
                "probabilities": {k: round(v * 100, 1) for k, v in sorted(rf_probs.items(), key=lambda item: -item[1])},
            },
            "linear_regression": {
                "predicted_rating": outfit_rating,
                "r2_score": self.metadata["linear_regression"]["r2_score"],
                "key_drivers": {
                    "color_harmony": round(features["color_harmony_score"], 1),
                    "occasion_alignment": round(target_prob * 10, 1),
                    "contrast_balance": round(features["contrast_balance"] * 10, 1),
                    "pattern_neatness": round((1.0 - features["avg_texture"]) * 10, 1),
                },
            },
            "color_analysis": color_feedback,
            "occasion_analysis": occasion_feedback,
            "garments": {
                "upper": upper,
                "lower": lower,
            },
            "segmentation": vision_result["segmentation"],
        }

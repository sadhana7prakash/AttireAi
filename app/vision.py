"""Computer vision pipeline: person/outfit segmentation, upper/lower parsing, and color/texture extraction."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans

from app.ml_core import build_feature_row

# Curated fashion color palette (name -> RGB) for perceptual color naming
FASHION_COLORS: dict[str, tuple[int, int, int]] = {
    "Jet Black": (22, 22, 26),
    "Charcoal Gray": (58, 62, 70),
    "Slate Gray": (112, 118, 128),
    "Silver Gray": (178, 182, 188),
    "Crisp White": (244, 245, 248),
    "Ivory / Cream": (240, 232, 212),
    "Beige / Khaki": (208, 188, 152),
    "Camel / Tan": (186, 142, 96),
    "Espresso Brown": (92, 58, 38),
    "Navy Blue": (28, 44, 84),
    "Royal Blue": (42, 86, 188),
    "Denim Blue": (72, 108, 152),
    "Sky Blue": (136, 186, 228),
    "Teal": (28, 124, 132),
    "Emerald Green": (28, 136, 86),
    "Olive Green": (96, 112, 58),
    "Sage Green": (146, 168, 142),
    "Mint Green": (152, 214, 182),
    "Crimson Red": (178, 34, 48),
    "Burgundy / Maroon": (112, 28, 46),
    "Coral / Salmon": (228, 108, 94),
    "Blush Pink": (234, 182, 192),
    "Magenta / Fuchsia": (196, 44, 132),
    "Lavender": (176, 156, 212),
    "Plum / Purple": (108, 48, 128),
    "Mustard / Gold": (208, 162, 46),
    "Bright Yellow": (238, 208, 56),
    "Burnt Orange": (202, 92, 38),
}


@dataclass
class GarmentSegmentInfo:
    """Extracted color, hex, name, and texture for a single garment zone."""

    rgb: tuple[int, int, int]
    hex_code: str
    color_name: str
    hue: float
    sat: float
    val: float
    texture: float


def rgb_to_hsv_360(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert RGB (0-255) to HSV with H in [0, 360], S in [0, 100], V in [0, 100]."""
    pixel = np.uint8([[[b, g, r]]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
    h = float(hsv[0]) * 2.0
    s = float(hsv[1]) / 255.0 * 100.0
    v = float(hsv[2]) / 255.0 * 100.0
    return h, s, v


def nearest_fashion_color_name(rgb: tuple[int, int, int]) -> str:
    """Find the closest human-readable fashion color name using weighted RGB distance."""
    r1, g1, b1 = rgb
    best_name = "Neutral Tone"
    best_dist = float("inf")
    for name, (r2, g2, b2) in FASHION_COLORS.items():
        # Perceptually weighted Euclidean distance
        rmean = (r1 + r2) / 2.0
        dr, dg, db = r1 - r2, g1 - g2, b1 - b2
        dist = math.sqrt(
            (2 + rmean / 256.0) * dr * dr
            + 4.0 * dg * dg
            + (2 + (255 - rmean) / 256.0) * db * db
        )
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _detect_face_box(gray: np.ndarray, bgr: np.ndarray | None = None) -> tuple[int, int, int, int] | None:
    """Detect the largest frontal face (via CascadeClassifier if present, else upper-frame skin contour)."""
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if cascade_cls is not None and data_mod is not None:
        cascade_path = data_mod.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cascade_cls(cascade_path)
        if not cascade.empty():
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(28, 28))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                return int(x), int(y), int(w), int(h)

    # OpenCV 5.x / headless fallback: locate compact skin-tone head region in upper 38% of frame
    if bgr is not None:
        h_img, w_img = bgr.shape[:2]
        upper_skin = _skin_mask(bgr[: int(h_img * 0.38), :])
        contours, _ = cv2.findContours(upper_skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < (h_img * w_img * 0.004) or area > (h_img * w_img * 0.12):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(1.0, float(h))
            if 0.55 <= aspect <= 1.6 and area > best_area:
                best_area = area
                best_box = (int(x), int(y), int(w), int(h))
        return best_box
    return None


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Return a binary mask (1=skin, 0=non-skin) using YCrCb skin-tone bounds."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 175, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (mask > 0).astype(np.uint8)


def _extract_dominant_color(bgr: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    """Run K-Means clustering on masked pixels and return dominant RGB tuple."""
    pixels_bgr = bgr[mask > 0]
    if len(pixels_bgr) < 25:
        # Fallback to median of non-zero image center
        h, w = bgr.shape[:2]
        patch = bgr[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]
        med = np.median(patch.reshape(-1, 3), axis=0)
        return int(med[2]), int(med[1]), int(med[0])

    # Subsample for speed
    if len(pixels_bgr) > 4000:
        idx = np.linspace(0, len(pixels_bgr) - 1, 4000, dtype=int)
        pixels_bgr = pixels_bgr[idx]

    pixels_rgb = pixels_bgr[:, ::-1].astype(np.float32)
    n_clusters = 3 if len(pixels_rgb) >= 60 else 1
    kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
    labels = kmeans.fit_predict(pixels_rgb)
    counts = np.bincount(labels)
    dominant_idx = int(np.argmax(counts))
    center = kmeans.cluster_centers_[dominant_idx]
    return (
        int(np.clip(round(center[0]), 0, 255)),
        int(np.clip(round(center[1]), 0, 255)),
        int(np.clip(round(center[2]), 0, 255)),
    )


def _compute_texture_complexity(gray: np.ndarray, mask: np.ndarray) -> float:
    """Measure pattern/texture edge density inside the masked garment region in [0, 1]."""
    area = int(np.sum(mask > 0))
    if area < 50:
        return 0.15
    edges = cv2.Canny(gray, 60, 150)
    masked_edges = edges[mask > 0]
    edge_density = float(np.mean(masked_edges > 0))
    # Normalize typical garment edge densities (0.01 solid -> 0.25+ busy pattern)
    return float(np.clip(edge_density * 2.8, 0.02, 0.95))


def _encode_png_base64(bgr: np.ndarray) -> str:
    """Encode an OpenCV BGR image to a base64 PNG data URI."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode segmentation preview image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def segment_and_extract_outfit(image_bytes: bytes) -> dict[str, Any]:
    """
    Segment the person/outfit from an image, isolate upper and lower garments,
    extract dominant colors + texture + ML features, and render a visual overlay.
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    orig_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if orig_bgr is None:
        raise ValueError("Could not decode image. Please upload a valid PNG, JPG, or WEBP image.")

    # Resize to consistent processing scale (max dimension 480px)
    h0, w0 = orig_bgr.shape[:2]
    scale = min(480.0 / max(h0, w0), 1.0)
    new_w, new_h = max(120, int(w0 * scale)), max(120, int(h0 * scale))
    bgr = cv2.resize(orig_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    face_box = _detect_face_box(gray, bgr)

    # Smart GrabCut initialization rectangle
    if face_box is not None:
        fx, fy, fw, fh = face_box
        rx = max(2, int(fx - 1.8 * fw))
        ry = max(2, int(fy - 0.35 * fh))
        rw = min(new_w - rx - 2, int(4.6 * fw))
        rh = min(new_h - ry - 2, int(new_h - ry - 4))
        rect = (rx, ry, max(40, rw), max(60, rh))
    else:
        rect = (
            int(new_w * 0.14),
            int(new_h * 0.05),
            max(40, int(new_w * 0.72)),
            max(60, int(new_h * 0.90)),
        )

    mask_gc = np.zeros((new_h, new_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(bgr, mask_gc, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    except cv2.error:
        fg_mask = np.zeros((new_h, new_w), np.uint8)
        rx, ry, rw, rh = rect
        fg_mask[ry : ry + rh, rx : rx + rw] = 1

    # Clean foreground silhouette
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    fg_coverage = float(np.mean(fg_mask > 0))
    if fg_coverage < 0.06:
        # Fallback if background & outfit blend too closely
        rx, ry, rw, rh = rect
        fg_mask[ry : ry + rh, rx : rx + rw] = 1
        fg_coverage = float(np.mean(fg_mask > 0))

    # Remove skin and face area so clothing color is pure
    clothing_mask = fg_mask.copy()
    skin = _skin_mask(bgr)
    # Only strip skin if sufficient non-skin pixels remain (in case of tan/beige garments)
    non_skin_candidate = clothing_mask * (1 - skin)
    if np.sum(non_skin_candidate) > 0.35 * np.sum(clothing_mask):
        clothing_mask = non_skin_candidate

    if face_box is not None:
        fx, fy, fw, fh = face_box
        head_cut_y = min(new_h - 1, int(fy + fh * 1.12))
        clothing_mask[:head_cut_y, :] = 0

    # Determine vertical garment bounds
    ys, xs = np.where(clothing_mask > 0)
    if len(ys) < 60:
        ys, xs = np.where(fg_mask > 0)
        clothing_mask = fg_mask.copy()

    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    body_h = max(20, y_max - y_min)
    split_y = y_min + int(body_h * 0.52)

    upper_mask = np.zeros_like(clothing_mask)
    upper_mask[y_min:split_y, :] = clothing_mask[y_min:split_y, :]

    lower_mask = np.zeros_like(clothing_mask)
    lower_mask[split_y : y_max + 1, :] = clothing_mask[split_y : y_max + 1, :]

    # If upper or lower region is nearly empty (e.g. close-up torso shot), borrow safely
    if np.sum(lower_mask) < 40:
        split_y = y_min + int(body_h * 0.65)
        upper_mask[y_min:split_y, :] = clothing_mask[y_min:split_y, :]
        lower_mask[split_y : y_max + 1, :] = clothing_mask[split_y : y_max + 1, :]

    # Extract color & texture info
    u_rgb = _extract_dominant_color(bgr, upper_mask)
    l_rgb = _extract_dominant_color(bgr, lower_mask)

    u_h, u_s, u_v = rgb_to_hsv_360(*u_rgb)
    l_h, l_s, l_v = rgb_to_hsv_360(*l_rgb)

    u_tex = _compute_texture_complexity(gray, upper_mask)
    l_tex = _compute_texture_complexity(gray, lower_mask)

    upper_info = GarmentSegmentInfo(
        rgb=u_rgb,
        hex_code=f"#{u_rgb[0]:02X}{u_rgb[1]:02X}{u_rgb[2]:02X}",
        color_name=nearest_fashion_color_name(u_rgb),
        hue=round(u_h, 1),
        sat=round(u_s, 1),
        val=round(u_v, 1),
        texture=round(u_tex, 3),
    )
    lower_info = GarmentSegmentInfo(
        rgb=l_rgb,
        hex_code=f"#{l_rgb[0]:02X}{l_rgb[1]:02X}{l_rgb[2]:02X}",
        color_name=nearest_fashion_color_name(l_rgb),
        hue=round(l_h, 1),
        sat=round(l_s, 1),
        val=round(l_v, 1),
        texture=round(l_tex, 3),
    )

    # Render segmentation visualization overlay
    vis = (bgr.astype(np.float32) * 0.28).astype(np.uint8)  # Dimmed background
    # Blend original foreground
    fg_bool = fg_mask > 0
    vis[fg_bool] = bgr[fg_bool]

    # Tinted overlay on upper (cyan-blue) and lower (amber-violet) garment zones
    overlay = vis.copy()
    overlay[upper_mask > 0] = (235, 165, 55)   # BGR cyan-blue
    overlay[lower_mask > 0] = (190, 95, 225)   # BGR magenta-violet
    vis = cv2.addWeighted(overlay, 0.30, vis, 0.70, 0)

    # Draw silhouette contours and split line
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (110, 235, 180), 2)
    cv2.line(vis, (x_min, split_y), (x_max, split_y), (255, 255, 255), 1, cv2.LINE_AA)

    # Labels
    cv2.putText(
        vis,
        f"UPPER: {upper_info.color_name}",
        (max(8, x_min), max(20, y_min + 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 240, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"LOWER: {lower_info.color_name}",
        (max(8, x_min), min(new_h - 10, split_y + 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 195, 255),
        1,
        cv2.LINE_AA,
    )

    features = build_feature_row(
        upper_hue=u_h,
        upper_sat=u_s,
        upper_val=u_v,
        lower_hue=l_h,
        lower_sat=l_s,
        lower_val=l_v,
        upper_texture=u_tex,
        lower_texture=l_tex,
        silhouette_coverage=fg_coverage,
    )

    return {
        "upper": {
            "rgb": list(upper_info.rgb),
            "hex": upper_info.hex_code,
            "color_name": upper_info.color_name,
            "hue": upper_info.hue,
            "saturation": upper_info.sat,
            "brightness": upper_info.val,
            "texture": upper_info.texture,
        },
        "lower": {
            "rgb": list(lower_info.rgb),
            "hex": lower_info.hex_code,
            "color_name": lower_info.color_name,
            "hue": lower_info.hue,
            "saturation": lower_info.sat,
            "brightness": lower_info.val,
            "texture": lower_info.texture,
        },
        "features": features,
        "segmentation": {
            "method": "OpenCV GrabCut + Face/Skin Exclusion + K-Means Clustering",
            "foreground_coverage": round(fg_coverage, 3),
            "face_detected": face_box is not None,
            "image_size": [new_w, new_h],
            "overlay_data_uri": _encode_png_base64(vis),
        },
    }

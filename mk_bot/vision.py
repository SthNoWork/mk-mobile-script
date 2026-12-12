import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

BASE_DIR = os.path.dirname(__file__)
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
LEARNED_DIR = os.path.join(BASE_DIR, "learned")
OPENROUTER_COOLDOWN_PATH = os.path.join(BASE_DIR, ".openrouter_cooldown")
VISION_MODELS = ["openrouter/free"]

VISION_PROMPT = (
    "You are inspecting an Android mobile game screenshot (Mortal Kombat Mobile or a third-party ad).\n"
    'First classify screen_type as "error" (a darkened MK Mobile error, profile out of sync, connection required, or maintenance popup), "game_menu" (a normal MK Mobile reward, popup, dialog, or menu screen), or "ad" (a third-party ad video/playable/countdown/close screen).\n'
    "Rules:\n"
    "1. If an ad video is still playing, a countdown timer is active, or a reward progress bar is incomplete, return:\n"
    '   {"screen_type": "ad", "action": "wait"}\n'
    "   HOWEVER, if ANY close/skip icon (X, >>, Skip, Close) is visible in a corner, ALWAYS return \"tap\" on that icon instead of \"wait\".\n"
    "2. If an external app store or browser is open, return:\n"
    '   {"screen_type": "ad", "action": "back"}\n'
    '3. For ANY "tap" action ("error", "game_menu", or "ad" close/skip/resume buttons), include a short snake_case screen_name and a tight button_box [x1, y1, x2, y2] around ONLY the opaque button or close/skip icon (excluding surrounding background):\n'
    '   {"screen_type": "error" | "game_menu" | "ad", "screen_name": "short_name", "action": "tap", "x": 0.0-1.0, "y": 0.0-1.0, "button_box": [x1, y1, x2, y2]}\n'
    '4. If screen_type is "error" or "game_menu" and there is no button to tap, return:\n'
    '   {"screen_type": "error" | "game_menu", "screen_name": "short_name", "action": "back"}\n'
    '5. If a loading spinner, black transition, or blank screen with no dialog/button is shown, return:\n'
    '   {"screen_type": "game_menu", "action": "wait"}\n\n'
    "Return valid JSON only. No markdown or explanation."
)

COOLDOWN_PROMPT = (
    "Read the ad refresh/cooldown countdown timer shown on this Mortal Kombat Mobile screen "
    "(e.g. '3h', '1h', '45m', '2d', '2h 15m'). "
    "MK Mobile truncates timers down, so convert ONLY the exact displayed value to seconds "
    "(e.g. '3h' -> 10800, '45m' -> 2700, '2d' -> 172800). "
    'Return valid JSON only: {"wait_seconds": <integer>} '
    "(use 12600 if no timer is readable)."
)

PACK_COOLDOWN_PROMPT = (
    "Read the countdown timers under DAILY GIFT PACK (max 24h) and BRONZE PACK (max 4h) "
    "on this Mortal Kombat Mobile Free Packs screen. "
    "MK Mobile truncates timers down, so when only hours are shown add 1 hour "
    "(e.g. '3h' -> 14400, '23h' -> 86400); if minutes/seconds are shown convert the displayed value "
    "(e.g. '45m' -> 2700). "
    'Return valid JSON only: {"daily_seconds": <integer>, "bronze_seconds": <integer>} '
    "(use 86400 / 14400 if unreadable)."
)

_TEMPLATE_CACHE = {}
_MATCH_LOGGER = None
_LAST_MATCH_SCORE = 0.0


def set_match_logger(fn):
    global _MATCH_LOGGER
    _MATCH_LOGGER = fn

SCREEN_ROIS = {
    "screens/home": (0.70, 0.11, 0.99, 0.28),
    "home_free_rewards": (0.28, 0.00, 0.53, 0.10),
    "screens/quest_map": (0.32, 0.07, 0.68, 0.24),
    "quest_claim_final": (0.62, 0.18, 0.95, 0.37),
    "quest_repeat_final": (0.00, 0.85, 0.26, 1.00),
    "screens/free_rewards_store": (0.00, 0.83, 0.22, 1.00),
    "screens/ad_watch_screen": (0.15, 0.08, 0.85, 0.23),
    "ad_mystery_pack": (0.65, 0.24, 0.99, 0.74),
    "ad_watch_btn_final": (0.36, 0.86, 0.64, 1.00),
    "add_to_kollection_final": (0.34, 0.88, 0.66, 1.00),
    "skip_all_final": (0.36, 0.88, 0.64, 1.00),
    "fuse_final": (0.36, 0.88, 0.64, 1.00),
    "popup_close_x_final": (0.87, 0.10, 0.98, 0.25),
    "errors/retry_connection_final": (0.20, 0.64, 0.80, 0.82),
    "screens/battle_map": (0.32, 0.08, 0.56, 0.22),
    "battle/battle_fight_btn_final": (0.60, 0.78, 0.91, 0.95),
    "battle/challenge_fight_btn": (0.50, 0.78, 0.78, 0.95),
    "battle/tower_fight_final": (0.60, 0.78, 0.91, 0.95),
    "battle/tower_refresh_ad_final": (0.60, 0.74, 0.76, 0.85),
    "battle/battle_presets_header": (0.10, 0.11, 0.40, 0.24),
    "battle/battle_not_auto": (0.49, 0.00, 0.63, 0.10),
    "battle/battle_on_auto": (0.49, 0.00, 0.63, 0.10),
    "battle/battle_win_continue_final": (0.33, 0.84, 0.67, 0.98),
    "battle/recharge_team_final": (0.02, 0.20, 0.23, 0.34),
    "battle/recharge_souls_final": (0.18, 0.50, 0.40, 0.65),
    "screens/free_packs_tab": (0.32, 0.13, 0.52, 0.26),
    "daily/pack_dice": (0.24, 0.45, 0.36, 0.66),
    "daily/pack_open_free_final": (0.17, 0.81, 0.44, 0.96),
    "daily/test_your_luck": (0.25, 0.06, 0.75, 0.28),
    "screens/realm_klash": (0.10, 0.12, 0.30, 0.22),
    "screens/quick_battle_menu": (0.08, 0.10, 0.36, 0.24),
    "qb/quick_battle_fight": (0.34, 0.14, 0.66, 0.24),
}

TOWER_MAP_LOCATIONS = {
    11: (0.276, 0.49),
    12: (0.586, 0.80),
    13: (0.692, 0.625),
    14: (0.742, 0.425),
    15: (0.527, 0.445),
    16: (0.405, 0.405),
    17: (0.215, 0.80),
    18: (0.390, 0.89),
}


def clear_template_cache():
    _TEMPLATE_CACHE.clear()


def decode_png(png_bytes):
    idx = png_bytes.find(b"\x89PNG\r\n\x1a\n")
    if idx > 0:
        png_bytes = png_bytes[idx:]
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode screenshot PNG")
    return img


def screen_brightness_stats(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    top_p95 = float(np.percentile(gray[0 : int(h * 0.09), :], 95))
    edges = np.concatenate(
        [
            gray[int(h * 0.12) : int(h * 0.88), : int(w * 0.10)].ravel(),
            gray[int(h * 0.12) : int(h * 0.88), int(w * 0.90) :].ravel(),
        ]
    )
    center = gray[int(h * 0.25) : int(h * 0.80), int(w * 0.15) : int(w * 0.85)]
    return top_p95, float(edges.mean()), float((center > 200).mean())


def is_darkened_overlay(image):
    top_p95, edge_mean, ctr_white = screen_brightness_stats(image)
    return top_p95 < 45.0 and edge_mean < 15.0 and ctr_white >= 0.008


def is_loading_screen(image):
    top_p95, edge_mean, ctr_white = screen_brightness_stats(image)
    return top_p95 < 45.0 and edge_mean < 15.0 and ctr_white < 0.004


SPINNER_ROI = (0.90, 0.84, 0.97, 0.96)


def is_loading_spinner_moving(img_a, img_b):
    a = crop_norm(img_a, SPINNER_ROI)
    b = crop_norm(img_b, SPINNER_ROI)
    if a.shape != b.shape or a.size == 0:
        return False
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    h, w = gray_a.shape
    yy, xx = np.ogrid[:h, :w]
    center_x, center_y = (w - 1) / 2.0, (h - 1) / 2.0
    radius = min(h, w) * 0.47
    circle = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius ** 2
    white_a = float((gray_a[circle] >= 180).mean())
    white_b = float((gray_b[circle] >= 180).mean())
    peak_white = max(white_a, white_b)
    if peak_white < 0.015 or peak_white > 0.55:
        return False
    white_delta = abs(white_b - white_a)
    diff = cv2.absdiff(gray_a, gray_b)
    changed_fraction = float((diff[circle] >= 15).mean())
    mean_change = float(diff[circle].mean())
    return white_delta >= 0.015 or (changed_fraction >= 0.05 and mean_change >= 4.0)


def is_featureless(image, min_std=18.0):
    if image is None or image.size == 0:
        return True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) < min_std


def is_mystery_pack_greyed_out(image):
    crop = crop_norm(image, SCREEN_ROIS["ad_mystery_pack"])
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    vivid = (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)
    return float(vivid.mean()) < 0.025


def is_region_greyed_out(image, roi, min_sat=25.0):
    crop = crop_norm(image, roi)
    if crop.size == 0:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean()) < min_sat


def is_defeat_banner(image):
    banner = crop_norm(image, (0.33, 0.56, 0.67, 0.72))
    if banner.size == 0:
        return False
    hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
    yellow = float(((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 160)).mean())
    red = float((((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100)).mean())
    return red >= 0.03 and yellow < 0.015


def screens_differ(img_a, img_b, threshold=18.0):
    a = cv2.resize(img_a, (160, 90), interpolation=cv2.INTER_AREA)
    b = cv2.resize(img_b, (160, 90), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(a, b))) >= threshold


def load_templates(names, screen_size=None):
    loaded = {}
    if not os.path.isdir(TEMPLATES_DIR):
        return loaded
    scale_key = None
    if screen_size is not None:
        sw, sh = screen_size
        sx, sy = sw / 1920.0, sh / 1080.0
        if abs(sx - 1.0) > 0.01 or abs(sy - 1.0) > 0.01:
            scale_key = (round(sx, 4), round(sy, 4))
    for name in names:
        cache_key = (name, scale_key)
        if cache_key in _TEMPLATE_CACHE:
            loaded[name] = _TEMPLATE_CACHE[cache_key]
            continue
        base_key = (name, None)
        if base_key not in _TEMPLATE_CACHE:
            if name.startswith("learned/"):
                path = os.path.join(LEARNED_DIR, *name.split("/")[1:]) + ".png"
            else:
                path = os.path.join(TEMPLATES_DIR, *name.split("/")) + ".png"
            if not os.path.isfile(path):
                continue
            raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            if raw.ndim == 3 and raw.shape[2] == 4:
                bgr = raw[:, :, :3]
                mask = (raw[:, :, 3] > 127).astype(np.uint8) * 255
                _TEMPLATE_CACHE[base_key] = (bgr, mask)
            elif raw.ndim == 2:
                _TEMPLATE_CACHE[base_key] = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            else:
                _TEMPLATE_CACHE[base_key] = raw[:, :, :3]
        tmpl = _TEMPLATE_CACHE[base_key]
        if scale_key is not None:
            sx, sy = scale_key
            if isinstance(tmpl, tuple):
                bgr, mask = tmpl
                th, tw = bgr.shape[:2]
                nw, nh = max(1, int(tw * sx)), max(1, int(th * sy))
                interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_LINEAR
                tmpl = (
                    cv2.resize(bgr, (nw, nh), interpolation=interp),
                    cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST),
                )
            else:
                th, tw = tmpl.shape[:2]
                nw, nh = max(1, int(tw * sx)), max(1, int(th * sy))
                interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_LINEAR
                tmpl = cv2.resize(tmpl, (nw, nh), interpolation=interp)
        _TEMPLATE_CACHE[cache_key] = tmpl
        loaded[name] = tmpl
    return loaded


def crop_norm(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)]


def match_template_loc(image, template, threshold=0.85):
    bgr, mask = template if isinstance(template, tuple) else (template, None)
    if image.shape[0] < bgr.shape[0] or image.shape[1] < bgr.shape[1]:
        return False, None
    if mask is not None:
        res = cv2.matchTemplate(image, bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.where(np.isfinite(res), res, -1.0)
    else:
        res = cv2.matchTemplate(image, bgr, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < threshold:
        return False, None
    th, tw = bgr.shape[:2]
    mx, my = max_loc
    patch = image[my : my + th, mx : mx + tw]
    if mask is not None:
        m = mask > 0
        if not np.any(m):
            return False, None
        t_px = bgr[m]
        p_px = patch[m]
    else:
        t_px = bgr.reshape(-1, 3)
        p_px = patch.reshape(-1, 3)
    t_mean = float(t_px.mean())
    if t_mean >= 18.0 and float(p_px.mean()) < t_mean * 0.60:
        return False, None
    if float(np.max(np.abs(p_px.mean(axis=0) - t_px.mean(axis=0)))) > 35.0:
        return False, None
    t_hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    p_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    t_h = t_hsv[m] if mask is not None else t_hsv.reshape(-1, 3)
    p_h = p_hsv[m] if mask is not None else p_hsv.reshape(-1, 3)
    t_sat = float(t_h[:, 1].mean())
    p_sat = float(p_h[:, 1].mean())
    if t_sat >= 35.0 and p_sat < t_sat * 0.55:
        return False, None
    t_vivid = float(((t_h[:, 1] > 70) & (t_h[:, 2] > 60)).mean())
    p_vivid = float(((p_h[:, 1] > 70) & (p_h[:, 2] > 60)).mean())
    if t_vivid >= 0.06 and p_vivid < t_vivid * 0.40:
        return False, None
    global _LAST_MATCH_SCORE
    _LAST_MATCH_SCORE = float(max_val)
    return True, max_loc


def match_template(image, template, threshold=0.85):
    matched, _ = match_template_loc(image, template, threshold=threshold)
    return matched


def match_roi(screen, tmpls, name, threshold=0.85):
    if name not in tmpls:
        return False
    region = crop_norm(screen, SCREEN_ROIS[name]) if name in SCREEN_ROIS else screen
    matched = match_template(region, tmpls[name], threshold=threshold)
    if matched and _MATCH_LOGGER is not None:
        _MATCH_LOGGER(name, _LAST_MATCH_SCORE)
    return matched


def match_roi_center(screen, tmpls, name, threshold=0.85):
    if name not in tmpls:
        return False, None
    h, w = screen.shape[:2]
    x1, y1, x2, y2 = SCREEN_ROIS.get(name, (0.0, 0.0, 1.0, 1.0))
    ox, oy = int(x1 * w), int(y1 * h)
    region = screen[oy : int(y2 * h), ox : int(x2 * w)]
    tmpl = tmpls[name]
    matched, loc = match_template_loc(region, tmpl, threshold=threshold)
    if not matched:
        return False, None
    if _MATCH_LOGGER is not None:
        _MATCH_LOGGER(name, _LAST_MATCH_SCORE)
    bgr = tmpl[0] if isinstance(tmpl, tuple) else tmpl
    cx = (ox + loc[0] + bgr.shape[1] / 2.0) / w
    cy = (oy + loc[1] + bgr.shape[0] / 2.0) / h
    return True, (cx, cy)


def has_red_badge(image, mx, my, min_pixels=150):
    h, w = image.shape[:2]
    sx, sy = w / 1920.0, h / 1080.0
    x1 = max(0, min(w, int(mx + 400 * sx)))
    x2 = max(0, min(w, int(mx + 480 * sx)))
    y1 = max(0, min(h, int(my - 55 * sy)))
    y2 = max(0, min(h, int(my + 35 * sy)))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 140, 140]), np.array([10, 255, 255])) | cv2.inRange(
        hsv, np.array([170, 140, 140]), np.array([180, 255, 255])
    )
    scaled_min = max(40, int(min_pixels * sx * sy))
    return int(np.count_nonzero(mask)) >= scaled_min


def find_tower_markers(image):
    h, w = image.shape[:2]
    scale_x, scale_y = w / 1920.0, h / 1080.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, np.array([15, 100, 45]), np.array([42, 255, 255]))
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers = []

    for contour in contours:
        area = cv2.contourArea(contour) / (scale_x * scale_y)
        x, y, bbox_width, bbox_height = cv2.boundingRect(contour)
        width = bbox_width / scale_x
        height = bbox_height / scale_y
        if not (160 <= area <= 400 and 18 <= width <= 32 and 18 <= height <= 34):
            continue
        if not 0.75 <= width / height <= 1.3:
            continue

        polygon = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        if cv2.contourArea(contour) / (bbox_width * bbox_height) < 0.35:
            continue

        marker_x = (x + bbox_width / 2.0) / w
        marker_y = (y + bbox_height / 2.0) / h
        if not (0.06 <= marker_x <= 0.94 and 0.24 <= marker_y <= 0.95):
            continue

        tap_x, tap_y = marker_x - 0.025, marker_y + 0.025
        plaque = crop_norm(image, (tap_x - 0.025, tap_y - 0.03, tap_x + 0.025, tap_y + 0.03))
        if plaque.size == 0:
            continue
        gray = cv2.cvtColor(plaque, cv2.COLOR_BGR2GRAY)
        if float((gray < 80).mean()) < 0.30 or float((gray > 180).mean()) < 0.025:
            continue
        markers.append((marker_x, marker_y))

    return sorted(markers, key=lambda point: (point[1], point[0]))


def tower_number_at(x, y, max_distance=0.07):
    number, location = min(
        TOWER_MAP_LOCATIONS.items(),
        key=lambda item: (item[1][0] - x) ** 2 + (item[1][1] - y) ** 2,
    )
    distance_squared = (location[0] - x) ** 2 + (location[1] - y) ** 2
    return number if distance_squared <= max_distance**2 else None


def has_green_hue(image, region_box, min_pixels=80):
    h, w = image.shape[:2]
    crop = crop_norm(image, region_box)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([40, 100, 100]), np.array([85, 255, 255]))
    scaled_min = max(30, int(min_pixels * (w * h) / (1920 * 1080)))
    return int(np.count_nonzero(mask)) >= scaled_min


def _load_env():
    env_path = os.path.join(BASE_DIR, "..", ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _encode_vision_jpeg(image, max_width=960, quality=75):
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / w
        image = cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode screenshot JPEG")
    return buf.tobytes()


def _get_openrouter_cooldown_until():
    try:
        with open(OPENROUTER_COOLDOWN_PATH, "r", encoding="utf-8") as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        return 0.0


def _set_openrouter_cooldown(seconds):
    until = time.time() + max(1.0, float(seconds))
    try:
        with open(OPENROUTER_COOLDOWN_PATH, "w", encoding="utf-8") as f:
            f.write(str(until))
    except OSError:
        pass


def _openrouter_vision_call(screen_img, prompt_text):
    remaining = _get_openrouter_cooldown_until() - time.time()
    if remaining > 0:
        return {"screen_type": "rate_limited", "action": "rate_limited", "retry_after": round(remaining, 1)}
    _load_env()
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set")
    h, w = screen_img.shape[:2]
    b64 = base64.b64encode(_encode_vision_jpeg(screen_img)).decode("ascii")
    prompt = f"Screenshot dimensions: {w}x{h} (width x height).\n" + prompt_text
    payload = {
        "model": VISION_MODELS[0],
        "models": VISION_MODELS,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            default_wait = 60.0
            try:
                settings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "settings.json")
                with open(settings_path, "r", encoding="utf-8") as f:
                    default_wait = float(json.load(f).get("openrouter", {}).get("rate_limit_default_sec", 60.0))
            except Exception:
                default_wait = 60.0
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait_sec = default_wait
            if retry_after:
                try:
                    wait_sec = max(15.0, min(120.0, float(retry_after)))
                except ValueError:
                    wait_sec = default_wait
            _set_openrouter_cooldown(wait_sec)
            return {"screen_type": "rate_limited", "action": "rate_limited", "retry_after": round(wait_sec, 1)}
        raise
    content = body["choices"][0]["message"]["content"].strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    return json.loads(content)


def ask_openrouter(screen_img):
    return _openrouter_vision_call(screen_img, VISION_PROMPT)


def ask_ad_cooldown_seconds(screen_img):
    try:
        data = _openrouter_vision_call(screen_img, COOLDOWN_PROMPT)
        raw_sec = int(data.get("wait_seconds", 12600))
        return max(300, min(7 * 86400, raw_sec + 120))
    except Exception:
        return 12600


def ask_pack_cooldown_seconds(screen_img):
    try:
        data = _openrouter_vision_call(screen_img, PACK_COOLDOWN_PROMPT)
        daily_sec = max(300, min(86400, int(data.get("daily_seconds", 86400))))
        bronze_sec = max(300, min(14400, int(data.get("bronze_seconds", 14400))))
        return daily_sec, bronze_sec
    except Exception:
        return 86400, 14400

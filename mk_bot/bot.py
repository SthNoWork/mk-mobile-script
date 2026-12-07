import argparse
import os
import random
import re
import subprocess
import sys
import threading
import time
import tkinter as tk

try:
    import winsound
except ImportError:
    winsound = None

_DIR = os.path.dirname(__file__)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

try:
    import cv2
    import numpy as np  # noqa: F401
except ModuleNotFoundError as exc:
    ans = input(f"Missing dependency ({exc.name}). Install opencv-python now? [y/N]: ").strip().lower()
    if ans == "y":
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python"])
        import cv2
        import numpy as np  # noqa: F401
    else:
        raise SystemExit(1)

from device import BotState, DeviceController, discover_mumu_instances, format_duration, format_hms, state_path_for_serial
from vision import (
    LEARNED_DIR,
    TEMPLATES_DIR,
    TOWER_CHECKS,
    ask_ad_cooldown_seconds,
    ask_openrouter,
    ask_pack_cooldown_seconds,
    ask_preset_location,
    clear_template_cache,
    crop_norm,
    decode_png,
    SCREEN_ROIS,
    has_bright_yellow,
    has_green_flame,
    has_loading_spinner_corner,
    is_corner_pulsing,
    is_darkened_overlay,
    is_defeat_banner,
    is_featureless,
    is_loading_screen,
    is_mystery_pack_greyed_out,
    is_region_greyed_out,
    load_templates,
    match_roi,
    match_roi_center,
    match_template,
    match_template_loc,
    screens_differ,
    set_match_logger,
)


class MKBot:
    def __init__(self, mode="IDLE", on_status=None, serial=None):
        self.ctrl = DeviceController(serial=serial)
        self.state = BotState(path=state_path_for_serial(self.ctrl.serial))
        self.mode = mode
        self.on_status = on_status
        self.paused = False
        self.stopped = False
        self.wake_event = threading.Event()
        self.wait_label = ""
        self.wait_remaining = 0.0
        self.tower_states = self.state.tower_states
        self.quest_miss_count = 0
        self.battle_miss_count = 0
        self.ad_llm_calls = 0
        self.ad_exit_hits = 0
        self.ad_no_btn_count = 0
        self._battle_preset_loaded = False
        self._qb_preset_loaded = False
        self._qb_in_fight = False
        self._qb_miss_count = 0
        self._spinner_streak = 0
        self._ad_open_fails = 0
        self._return_to_main = False
        self._timer_checked_packs = False
        self._timer_checked_ads = False
        self._learned_fail_counts = {}
        self._last_img_log = ("", 0.0)
        set_match_logger(self._on_template_match)

    def _on_template_match(self, name, score):
        now = time.monotonic()
        last_name, last_ts = self._last_img_log
        if name == last_name and (now - last_ts) < 1.2:
            return
        self._last_img_log = (name, now)
        self._emit(f"[img] {name}.png ({score:.2f})")

    def _emit(self, msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self.on_status:
            self.on_status(line)

    def set_auto_ads(self, enabled):
        self.state.auto_ads = bool(enabled)
        self.state.save()
        self._emit(f"Auto-Ads {'enabled' if self.state.auto_ads else 'disabled'}")

    def set_spend_souls(self, enabled):
        self.state.spend_souls_recharge = bool(enabled)
        self.state.save()
        self._emit(f"Spend 3 Souls recharge {'enabled' if self.state.spend_souls_recharge else 'disabled'}")

    def _play_alert(self):
        try:
            if winsound is not None:
                for _ in range(3):
                    winsound.Beep(880, 350)
                    time.sleep(0.1)
                return
        except Exception:
            pass
        print("\a", end="", flush=True)

    def set_mode(self, mode):
        self.mode = mode
        if mode != "IDLE":
            self.paused = False
        if mode == "MAIN_MODE":
            self._return_to_main = True
        elif mode != "AD_MODE":
            self._return_to_main = False
        if mode == "CHECK_TIMERS_MODE":
            self._timer_checked_packs = False
            self._timer_checked_ads = False
        self.ad_exit_hits = 0
        self.ad_no_btn_count = 0
        self._battle_preset_loaded = False
        self._qb_preset_loaded = False
        self._qb_in_fight = False
        self._qb_miss_count = 0
        self._spinner_streak = 0
        self._ad_open_fails = 0
        self.state.last_action = f"mode:{mode}"
        self.state.save()
        self.wake_event.set()
        self._emit(f"Switched to {mode}")

    def refresh(self):
        self.ctrl._screen_size = None
        clear_template_cache()
        self.quest_miss_count = 0
        self.battle_miss_count = 0
        self.ad_llm_calls = 0
        self.ad_exit_hits = 0
        self.ad_no_btn_count = 0
        self._battle_preset_loaded = False
        self._qb_preset_loaded = False
        self._qb_in_fight = False
        self._qb_miss_count = 0
        self._spinner_streak = 0
        self._ad_open_fails = 0
        self._learned_fail_counts.clear()
        for k in self.state.tower_states:
            self.state.tower_states[k] = "--"
        self.state.save()
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.wake_event.set()
        self._emit("Refreshed -> re-checking screen")

    def manual_restart_game(self):
        def _do():
            self._emit("Manual restart of game")
            self.ctrl.restart_game()
            self.quest_miss_count = 0
            self.battle_miss_count = 0
            self._qb_miss_count = 0
            self._spinner_streak = 0
            self._ad_open_fails = 0
            self.state.next_restart_ts = time.time() + random.uniform(4 * 3600, 6 * 3600)
            self.state.set_screen("restarting", "manual_restart")
            self._wait_for_home_after_restart()
            self.wake_event.set()

        threading.Thread(target=_do, daemon=True).start()

    def switch_instance(self, serial):
        self.mode = "IDLE"
        self.paused = False
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.ctrl.switch_serial(serial)
        self.state = BotState(path=state_path_for_serial(self.ctrl.serial))
        self.tower_states = self.state.tower_states
        self.quest_miss_count = 0
        self.battle_miss_count = 0
        self._qb_miss_count = 0
        self._battle_preset_loaded = False
        self._qb_preset_loaded = False
        self._qb_in_fight = False
        self._spinner_streak = 0
        self._ad_open_fails = 0
        self._return_to_main = False
        self._timer_checked_packs = False
        self._timer_checked_ads = False
        clear_template_cache()
        self.wake_event.set()
        self._emit(f"Switched instance -> {self.ctrl.serial}")

    def _sleep_jittered(self, base_sec, reason="next check"):
        jitter = random.choice((-1, 1)) * random.uniform(0.4, 1.0)
        total = max(0.5, base_sec + jitter)
        self.wake_event.clear()
        self.wait_label = reason
        self.wait_remaining = total
        self._emit(f"{self.mode}: waiting {total:.1f}s ({reason})")
        end = time.monotonic() + total
        while not self.stopped and time.monotonic() < end:
            if self.paused or self.wake_event.is_set():
                break
            rem = max(0.0, end - time.monotonic())
            self.wait_remaining = rem
            self.wake_event.wait(min(0.25, rem))
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.wake_event.clear()

    def _prune_learned(self, bucket, key):
        self.ctrl.learned_screens.get(bucket, {}).pop(key, None)
        self.ctrl.controls.pop(key, None)
        tpath = os.path.join(TEMPLATES_DIR, "learned", bucket, f"{key}.png")
        if os.path.isfile(tpath):
            try:
                os.remove(tpath)
            except OSError:
                pass
        self._learned_fail_counts.pop(key, None)
        self.ctrl.save_config()
        clear_template_cache()
        self._emit(f"Pruned ineffective learned [{bucket}] '{key}'")

    def _check_learned(self, screen, buckets=None):
        if buckets is None:
            buckets = ("error", "game", "ad") if self.mode == "AD_MODE" else ("error", "game")
        h, w = screen.shape[:2]
        for bucket in buckets:
            entries = self.ctrl.learned_screens.get(bucket, {})
            if not entries:
                continue
            tmpl_names = [f"learned/{bucket}/{key}" for key in entries]
            tmpls = load_templates(tmpl_names, screen_size=(w, h))
            threshold = 0.80 if bucket == "ad" else 0.82
            for key, meta in list(entries.items()):
                tname = f"learned/{bucket}/{key}"
                if tname not in tmpls or key not in self.ctrl.controls:
                    continue
                if is_featureless(tmpls[tname]):
                    self._prune_learned(bucket, key)
                    continue
                roi = meta.get("roi")
                region = crop_norm(screen, roi) if roi else screen
                if match_template(region, tmpls[tname], threshold=threshold):
                    self._emit(f"{self.mode}: learned [{bucket}] '{key}' -> acting")
                    self.ctrl.press(key)
                    self._sleep_jittered(2.0 if bucket != "ad" else 2.5, f"running {key}")
                    if not self.stopped and not self.paused:
                        after = decode_png(self.ctrl.screencap())
                        if screens_differ(screen, after, threshold=4.0):
                            self._learned_fail_counts[key] = 0
                            return True
                        fails = self._learned_fail_counts.get(key, 0) + 1
                        self._learned_fail_counts[key] = fails
                        self._emit(f"{self.mode}: learned '{key}' had no effect ({fails}/2)")
                        if fails >= 2:
                            self._prune_learned(bucket, key)
                            continue
                    return True
        return False

    def _learn_from_vision(self, screen, decision):
        action = decision.get("action")
        if action not in ("tap", "back"):
            return
        if action == "tap" and ("x" not in decision or "y" not in decision):
            return
        stype = decision.get("screen_type", "game_menu")
        if stype == "error":
            bucket = "error"
        elif stype == "ad":
            bucket = "ad"
        else:
            bucket = "error" if is_darkened_overlay(screen) else "game"
        raw_name = str(decision.get("screen_name", "screen")).lower()
        base_slug = re.sub(r"[^a-z0-9]+", "_", raw_name).strip("_") or "screen"
        base_key = base_slug if base_slug.startswith("learned_") else f"learned_{base_slug}"

        h, w = screen.shape[:2]
        entries = self.ctrl.learned_screens[bucket]
        if entries:
            existing_tmpls = load_templates([f"learned/{bucket}/{ek}" for ek in entries], screen_size=(w, h))
            for ek, meta in entries.items():
                tname = f"learned/{bucket}/{ek}"
                if tname not in existing_tmpls or ek not in self.ctrl.controls or meta.get("action") != action:
                    continue
                roi = meta.get("roi")
                region = crop_norm(screen, roi) if roi else screen
                if match_template(region, existing_tmpls[tname], threshold=0.88):
                    if action != "tap" or (
                        abs(self.ctrl.controls[ek]["x"] - float(decision["x"])) <= 0.04
                        and abs(self.ctrl.controls[ek]["y"] - float(decision["y"])) <= 0.04
                    ):
                        return

        key, slug = base_key, base_slug
        n = 2
        while key in entries or key in self.ctrl.controls:
            key = f"{base_key}_{n}"
            slug = f"{base_slug}_{n}"
            n += 1

        box = decision.get("button_box")
        valid_box = False
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                x1, y1, x2, y2 = [float(v) for v in box]
                if 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0 and (x2 - x1) >= 0.02 and (y2 - y1) >= 0.02:
                    valid_box = True
            except (TypeError, ValueError):
                valid_box = False
        if not valid_box:
            if action == "tap":
                x, y = float(decision["x"]), float(decision["y"])
                if bucket == "ad":
                    x1, y1 = max(0.0, x - 0.04), max(0.0, y - 0.04)
                    x2, y2 = min(1.0, x + 0.04), min(1.0, y + 0.04)
                else:
                    x1, y1 = max(0.0, x - 0.10), max(0.0, y - 0.045)
                    x2, y2 = min(1.0, x + 0.10), min(1.0, y + 0.045)
            else:
                x1, y1, x2, y2 = (0.30, 0.25, 0.70, 0.45)

        btn = crop_norm(screen, (x1, y1, x2, y2))
        if is_featureless(btn):
            self._emit(f"Skipped learning '{key}' (flat/featureless crop)")
            return

        os.makedirs(os.path.join(LEARNED_DIR, bucket), exist_ok=True)
        os.makedirs(os.path.join(TEMPLATES_DIR, "learned", bucket), exist_ok=True)
        cv2.imwrite(os.path.join(LEARNED_DIR, bucket, f"{slug}.png"), screen)

        if (w, h) != (1920, 1080):
            nw = max(1, int(round(btn.shape[1] * 1920.0 / w)))
            nh = max(1, int(round(btn.shape[0] * 1080.0 / h)))
            btn = cv2.resize(btn, (nw, nh), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(TEMPLATES_DIR, "learned", bucket, f"{key}.png"), btn)

        pad = 0.04 if bucket == "ad" else 0.06
        padded_roi = [
            max(0.0, round(x1 - pad, 4)),
            max(0.0, round(y1 - pad, 4)),
            min(1.0, round(x2 + pad, 4)),
            min(1.0, round(y2 + pad, 4)),
        ]
        if action == "tap":
            x, y = float(decision["x"]), float(decision["y"])
            self.ctrl.controls[key] = {"type": "tap_norm", "x": round(x, 4), "y": round(y, 4)}
        else:
            self.ctrl.controls[key] = {"type": "keyevent", "keycode": 4}
        self.ctrl.learned_screens[bucket][key] = {"roi": padded_roi, "action": action}
        self.ctrl.save_config()
        clear_template_cache()
        self._emit(f"Learned [{bucket}] '{key}' ({action}) -> saved to controls.json")

    def _handle_vision_action(self, decision, screen=None):
        action = decision.get("action")
        stype = decision.get("screen_type", "unknown")
        if action == "back":
            self._emit(f"OpenRouter ({stype}) -> back")
            self.ctrl.press("go_back")
        elif action == "tap":
            x, y = float(decision["x"]), float(decision["y"])
            self._emit(f"OpenRouter ({stype}) -> tap ({x:.2f}, {y:.2f})")
            self.ctrl.tap_norm(x, y)
        else:
            self._emit(f"OpenRouter ({stype}) -> wait")
            return

        if screen is not None and action in ("tap", "back"):
            self.wake_event.wait(2.0)
            if not self.stopped and not self.wake_event.is_set():
                after = decode_png(self.ctrl.screencap())
                if screens_differ(screen, after, threshold=4.0):
                    self._learn_from_vision(screen, decision)
                else:
                    self._emit("OpenRouter action had no effect -> skipped learning")

    def _wait_for_home_after_restart(self, timeout=90.0):
        self._sleep_jittered(8.0, "launching MK Mobile")
        end = time.monotonic() + timeout
        popup_streak = 0
        while not self.stopped and time.monotonic() < end:
            focus = self.ctrl.get_current_focus()
            if self.ctrl.game_package not in focus:
                self.ctrl.ensure_game_foreground()
                self._sleep_jittered(3.0, "waiting for game")
                continue
            screen = decode_png(self.ctrl.screencap())
            h, w = screen.shape[:2]
            tmpls = load_templates(["home_quest"], screen_size=(w, h))
            if match_roi(screen, tmpls, "home_quest", threshold=0.85):
                self.state.set_screen("home", "restart_complete")
                self._emit("Restart complete -> Home screen detected")
                return True
            if self._guard_screen(screen, focus=focus):
                popup_streak = 0
                continue
            if self._check_learned(screen, buckets=("error", "game")):
                popup_streak = 0
                continue
            popup_streak += 1
            if popup_streak >= 2:
                popup_streak = 0
                self.state.bump_stat("llm_calls")
                self._emit("Restart: dismissing startup popup via OpenRouter")
                try:
                    self._handle_vision_action(ask_openrouter(screen), screen=screen)
                except Exception:
                    self.ctrl.press("back_button")
                self._sleep_jittered(2.5, "closing startup popup")
            else:
                self._sleep_jittered(2.5, "waiting for Home screen")
        self._emit("Restart: timed out waiting for Home screen")
        return False

    def _check_restart(self):
        if self.mode == "IDLE":
            return
        if time.time() >= self.state.next_restart_ts:
            self._emit("Scheduled restart of game")
            self.ctrl.restart_game()
            self.quest_miss_count = 0
            self.ad_llm_calls = 0
            self.ad_exit_hits = 0
            self.ad_no_btn_count = 0
            self.state.next_restart_ts = time.time() + random.uniform(4 * 3600, 6 * 3600)
            self.state.set_screen("restarting", "scheduled_restart")
            self._wait_for_home_after_restart()

    def _read_and_save_ad_cooldown(self, screen):
        self._emit("AD: reading cooldown timer via OpenRouter")
        self.state.bump_stat("llm_calls")
        wait_sec = ask_ad_cooldown_seconds(screen)
        self.state.set_ad_cooldown_seconds(wait_sec)
        self._emit(f"AD: cooldown ~{format_duration(wait_sec)} -> saved to state.json")

    def _handle_darkened_error(self, screen):
        self.state.set_screen("darkened_error", "handle_darkened_error")
        self.state.bump_stat("errors_handled")
        h, w = screen.shape[:2]
        err_tmpls = load_templates(["errors/retry_connection_final"], screen_size=(w, h))
        matched, pos = match_roi_center(screen, err_tmpls, "errors/retry_connection_final", threshold=0.80)
        if matched:
            self._emit(f"{self.mode}: darkened error -> RETRY")
            self.ctrl.tap_norm(pos[0], pos[1])
            self._sleep_jittered(3.0, "retrying error")
            return True
        if self._check_learned(screen, buckets=("error",)):
            return True
        self._emit(f"{self.mode}: unknown darkened popup -> asking OpenRouter ({w}x{h})")
        self.state.bump_stat("llm_calls")
        self._handle_vision_action(ask_openrouter(screen), screen=screen)
        self._sleep_jittered(3.0, "handling darkened popup")
        return True

    def _guard_screen(self, screen, focus=""):
        if "com.android.vending" in focus or "com.android.chrome" in focus:
            self.state.set_screen("external_app", "go_back")
            self.state.bump_stat("errors_handled")
            self._emit(f"{self.mode}: external app detected -> back")
            self.ctrl.press("go_back")
            self._sleep_jittered(2.0, "closing external app")
            return True
        if "launcher" in focus.lower():
            self.state.set_screen("launcher_crash", "restart_game")
            self.state.bump_stat("errors_handled")
            self._emit(f"{self.mode}: game exited to launcher -> relaunching")
            self.ctrl.restart_game()
            self._wait_for_home_after_restart()
            return True
        h, w = screen.shape[:2]
        guard_tmpls = load_templates(
            [
                "errors/retry_connection_final",
                "add_to_kollection_final",
                "skip_all_final",
                "fuse_final",
                "popup_close_x_final",
            ],
            screen_size=(w, h),
        )
        matched_retry, retry_pos = match_roi_center(screen, guard_tmpls, "errors/retry_connection_final", threshold=0.80)
        if matched_retry:
            self.state.set_screen("retry_connection", "tap_retry")
            self.state.bump_stat("errors_handled")
            self._emit(f"{self.mode}: RETRY popup -> tapping")
            self.ctrl.tap_norm(retry_pos[0], retry_pos[1])
            self._sleep_jittered(3.0, "retrying connection")
            return True
        if "GameActivity" in focus and is_darkened_overlay(screen):
            return self._handle_darkened_error(screen)
        if "GameActivity" in focus and is_loading_screen(screen):
            self.state.set_screen("loading_screen", "wait_loading")
            self._emit(f"{self.mode}: loading screen -> waiting")
            self._sleep_jittered(2.0, "loading screen")
            return True
        if "GameActivity" in focus and has_loading_spinner_corner(screen):
            self.wake_event.wait(0.4)
            if not self.stopped and not self.wake_event.is_set():
                check_spin = decode_png(self.ctrl.screencap())
                if is_corner_pulsing(screen, check_spin):
                    self._spinner_streak += 1
                    if self._spinner_streak >= 15:
                        self._spinner_streak = 0
                        self.state.bump_stat("errors_handled")
                        self.state.set_screen("stuck_loading", "restart_game")
                        self._emit(f"{self.mode}: stuck loading (>40s) -> restarting game")
                        self.ctrl.restart_game()
                        self._wait_for_home_after_restart()
                        return True
                    self.state.set_screen("loading_spinner", "wait_spinner")
                    self._emit(f"{self.mode}: loading spinner pulsing ({self._spinner_streak}/15) -> waiting")
                    self._sleep_jittered(2.0, "loading spinner")
                    return True
        self._spinner_streak = 0
        matched_add, add_pos = match_roi_center(screen, guard_tmpls, "add_to_kollection_final", threshold=0.80)
        if matched_add:
            self.state.set_screen("add_to_kollection", "tap_add_to_kollection")
            self._emit(f"{self.mode}: ADD TO KOLLECTION -> tapping")
            self.ctrl.tap_norm(add_pos[0], add_pos[1])
            self._sleep_jittered(2.5, "adding to kollection")
            return True
        matched_skip, skip_pos = match_roi_center(screen, guard_tmpls, "skip_all_final", threshold=0.80)
        if matched_skip:
            self.state.set_screen("skip_all", "tap_skip_all")
            self._emit(f"{self.mode}: SKIP ALL -> tapping")
            self.ctrl.tap_norm(skip_pos[0], skip_pos[1])
            self._sleep_jittered(2.5, "skipping all cards")
            return True
        matched_fuse, fuse_pos = match_roi_center(screen, guard_tmpls, "fuse_final", threshold=0.80)
        if matched_fuse:
            self.state.set_screen("fuse", "tap_fuse")
            self._emit(f"{self.mode}: FUSE -> tapping")
            self.ctrl.tap_norm(fuse_pos[0], fuse_pos[1])
            self._sleep_jittered(2.5, "fusing card")
            return True
        matched_x, x_pos = match_roi_center(screen, guard_tmpls, "popup_close_x_final", threshold=0.80)
        if matched_x:
            self.state.set_screen("promo_popup", "close_popup_x")
            self._emit(f"{self.mode}: promo popup X -> tapping")
            self.ctrl.tap_norm(x_pos[0], x_pos[1])
            self._sleep_jittered(2.0, "closing promo popup")
            return True
        return False

    def safe_press(self, name, min_delay=1.0):
        check = decode_png(self.ctrl.screencap())
        h, w = check.shape[:2]
        err_tmpls = load_templates(["errors/retry_connection_final"], screen_size=(w, h))
        if is_darkened_overlay(check) or match_roi_center(check, err_tmpls, "errors/retry_connection_final", threshold=0.80)[0]:
            self._emit(f"{self.mode}: darkened screen before '{name}' -> routing to error handler")
            self._handle_darkened_error(check)
            return False
        self.ctrl.press(name, min_delay=min_delay)
        return True

    def safe_tap_norm(self, x, y, label="tap", min_delay=1.0):
        check = decode_png(self.ctrl.screencap())
        h, w = check.shape[:2]
        err_tmpls = load_templates(["errors/retry_connection_final"], screen_size=(w, h))
        if is_darkened_overlay(check) or match_roi_center(check, err_tmpls, "errors/retry_connection_final", threshold=0.80)[0]:
            self._emit(f"{self.mode}: darkened screen before '{label}' -> routing to error handler")
            self._handle_darkened_error(check)
            return False
        self.ctrl.tap_norm(x, y, min_delay=min_delay)
        return True

    def _try_back_to_home(self, max_presses=5):
        self._emit(f"{self.mode}: unknown screen -> trying back_button (up to {max_presses}x)")
        for i in range(max_presses):
            if self.stopped or self.paused or self.wake_event.is_set():
                return False
            if not self.safe_press("back_button"):
                return True
            cur = decode_png(self.ctrl.screencap())
            h, w = cur.shape[:2]
            tmpls = load_templates(["home_quest", "quest_map", "battle/battle_map"], screen_size=(w, h))
            if (
                match_roi(cur, tmpls, "home_quest", threshold=0.85)
                or match_roi(cur, tmpls, "quest_map", threshold=0.85)
                or match_roi(cur, tmpls, "battle/battle_map", threshold=0.85)
            ):
                self._emit(f"{self.mode}: back_button ({i + 1}/{max_presses}) reached known screen")
                return True
        if not self.stopped and not self.paused and not self.wake_event.is_set():
            cur = decode_png(self.ctrl.screencap())
            self.state.bump_stat("llm_calls")
            self._emit(f"{self.mode}: back_button failed -> asking OpenRouter")
            try:
                self._handle_vision_action(ask_openrouter(cur), screen=cur)
                self._sleep_jittered(2.5, "handling unknown screen")
                return True
            except Exception as exc:
                self._emit(f"{self.mode}: OpenRouter fallback error: {exc}")
        return False

    def _wait_while_loading(self, max_wait=8.0):
        end = time.monotonic() + max_wait
        prev = None
        while not self.stopped and not self.paused and not self.wake_event.is_set() and time.monotonic() < end:
            cur = decode_png(self.ctrl.screencap())
            focus = self.ctrl.get_current_focus()
            if self._guard_screen(cur, focus=focus):
                prev = cur
                continue
            if prev is not None and has_loading_spinner_corner(cur) and is_corner_pulsing(prev, cur):
                self.wait_label = "loading request"
                self.wait_remaining = max(0.0, end - time.monotonic())
                self.wake_event.wait(0.6)
                prev = cur
                continue
            break
        self.wait_remaining = 0.0
        self.wait_label = ""

    def _claim_rewards_loop(self, max_steps=8):
        for _ in range(max_steps):
            if self.stopped or self.paused or self.wake_event.is_set():
                return
            self._wait_while_loading(6.0)
            cur = decode_png(self.ctrl.screencap())
            focus = self.ctrl.get_current_focus()
            if self._guard_screen(cur, focus=focus):
                continue
            if self._check_learned(cur, buckets=("error", "game")):
                continue
            break

    def _watch_single_ad(self, trigger_ctrl, pre_screen, tmpls, return_to_game=False):
        if not self.safe_press(trigger_ctrl):
            return False
        opened = False
        changed_streak = 0
        prev_check = pre_screen
        self.wake_event.clear()
        for i in range(20):
            if self.stopped or self.wake_event.is_set():
                self.wait_remaining = 0.0
                self.wait_label = ""
                return False
            self.wait_label = "waiting for ad to open"
            self.wait_remaining = float(20 - i)
            self.wake_event.wait(1.0)
            if self.stopped or self.wake_event.is_set():
                self.wait_remaining = 0.0
                self.wait_label = ""
                return False
            check_screen = decode_png(self.ctrl.screencap())
            if is_darkened_overlay(check_screen) or match_roi_center(
                check_screen, tmpls, "errors/retry_connection_final", threshold=0.80
            )[0]:
                self.wait_remaining = 0.0
                self.wait_label = ""
                self._handle_darkened_error(check_screen)
                return False
            if (
                match_roi(check_screen, tmpls, "add_to_kollection_final", threshold=0.80)
                or match_roi(check_screen, tmpls, "skip_all_final", threshold=0.80)
                or match_roi(check_screen, tmpls, "fuse_final", threshold=0.80)
            ):
                self.wait_remaining = 0.0
                self.wait_label = ""
                self._guard_screen(check_screen, focus="GameActivity")
                return False
            if self._check_learned(check_screen, buckets=("error", "game")):
                self.wait_remaining = 0.0
                self.wait_label = ""
                return False
            focus = self.ctrl.get_current_focus()
            if focus and "GameActivity" not in focus:
                opened = True
                break
            if is_loading_screen(check_screen) or (
                has_loading_spinner_corner(check_screen) and is_corner_pulsing(prev_check, check_screen)
            ):
                changed_streak = 0
                prev_check = check_screen
                continue
            prev_check = check_screen
            if (
                not match_roi(check_screen, tmpls, trigger_ctrl, threshold=0.80)
                and not match_roi(check_screen, tmpls, "ad_watch_btn_final", threshold=0.85)
                and not match_roi(check_screen, tmpls, "ad_watch_screen", threshold=0.85)
                and not match_roi(check_screen, tmpls, "ad_mystery_pack", threshold=0.85)
                and screens_differ(pre_screen, check_screen)
            ):
                changed_streak += 1
                if changed_streak >= 2:
                    opened = True
                    break
            else:
                changed_streak = 0
        self.wait_remaining = 0.0
        self.wait_label = ""
        if not opened:
            self._ad_open_fails += 1
            if self._ad_open_fails >= 3:
                self._ad_open_fails = 0
                self.state.bump_stat("errors_handled")
                self.state.set_screen("ad_stuck_loading", "restart_game")
                self._emit("AD: ad failed to load 3x -> restarting game")
                self.ctrl.restart_game()
                self._wait_for_home_after_restart()
                return False
            self._emit(f"AD: ad did not open (20s, {self._ad_open_fails}/3) -> retrying")
            self._sleep_jittered(2.0, "retrying ad")
            return False

        self._ad_open_fails = 0

        self.state.set_screen("ad_playing", "watching_ad")
        self.state.bump_stat("ads_watched")
        self._emit("AD: ad opened -> starting 35s countdown")
        self.wake_event.clear()
        end = time.monotonic() + 35.0
        next_probe = time.monotonic() + 3.0
        self.wait_label = "watching ad (35s)"
        while not self.stopped and time.monotonic() < end:
            if self.paused or self.wake_event.is_set():
                break
            rem = max(0.0, end - time.monotonic())
            self.wait_remaining = rem
            if time.monotonic() >= next_probe:
                next_probe = time.monotonic() + 3.0
                probe = decode_png(self.ctrl.screencap())
                if is_darkened_overlay(probe):
                    self._handle_darkened_error(probe)
                    break
                if (
                    match_roi_center(probe, tmpls, "errors/retry_connection_final", threshold=0.80)[0]
                    or match_roi(probe, tmpls, "add_to_kollection_final", threshold=0.80)
                    or match_roi(probe, tmpls, "skip_all_final", threshold=0.80)
                    or match_roi(probe, tmpls, "fuse_final", threshold=0.80)
                    or match_roi(probe, tmpls, "ad_watch_btn_final", threshold=0.85)
                    or match_roi(probe, tmpls, "battle/battle_fight_btn_final", threshold=0.85)
                ):
                    self._emit("AD: screen returned early -> ending countdown")
                    break
                if self._check_learned(probe, buckets=("error", "game", "ad")):
                    break
            self.wake_event.wait(min(0.25, rem))
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.wake_event.clear()

        if return_to_game:
            for _ in range(10):
                if self.stopped or self.paused or self.wake_event.is_set():
                    break
                focus = self.ctrl.get_current_focus()
                cur = decode_png(self.ctrl.screencap())
                if self._guard_screen(cur, focus=focus):
                    continue
                if (
                    match_roi(cur, tmpls, "battle/battle_fight_btn_final", threshold=0.85)
                    or match_roi(cur, tmpls, "battle/battle_map", threshold=0.85)
                    or match_roi(cur, tmpls, "home_quest", threshold=0.85)
                ):
                    break
                if self._check_learned(cur, buckets=("error", "game", "ad")):
                    continue
                self.state.bump_stat("llm_calls")
                self._emit("AD: closing recharge ad via OpenRouter")
                self._handle_vision_action(ask_openrouter(cur), screen=cur)
                self._sleep_jittered(4.0, "closing recharge ad")
        return True

    def _tap_free_rewards_banner(self, screen, tmpls, prefix="AD"):
        if match_roi(screen, tmpls, "home_free_rewards", threshold=0.75):
            self.ctrl.press("home_free_rewards", min_delay=0.3)
            self.state.set_screen("home", "open_free_rewards")
            self._emit(f"{prefix}: FREE REWARDS banner -> fast tap")
            self._sleep_jittered(2.0, "opening Free Rewards")
            return True
        self._emit(f"{prefix}: spam-scanning carousel for FREE REWARDS banner")
        end = time.monotonic() + 20.0
        while not self.stopped and not self.paused and not self.wake_event.is_set() and time.monotonic() < end:
            cur = decode_png(self.ctrl.screencap())
            if match_roi(cur, tmpls, "home_free_rewards", threshold=0.75):
                self.ctrl.press("home_free_rewards", min_delay=0.3)
                self.state.set_screen("home", "open_free_rewards")
                self._emit(f"{prefix}: FREE REWARDS banner appeared -> fast tap")
                self._sleep_jittered(2.0, "opening Free Rewards")
                return True
        return False

    def step_quest(self):
        self._emit("QUEST: capturing screen")
        focus = self.ctrl.get_current_focus()
        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            self.quest_miss_count = 0
            return
        tmpls = load_templates(
            [
                "home_quest",
                "quest_map",
                "tower11_ready",
                "tower14_ready",
                "tower17_ready",
                "quest_claim_final",
                "quest_repeat_final",
                "ad_watch_screen",
                "ad_mystery_pack",
                "free_rewards_store",
            ],
            screen_size=(screen.shape[1], screen.shape[0]),
        )

        if match_roi(screen, tmpls, "home_quest", threshold=0.85):
            self.quest_miss_count = 0
            self.state.set_screen("home", "open_quest_mode")
            self._emit("QUEST: home screen -> opening Quest Mode")
            if self.safe_press("home_quest"):
                self._sleep_jittered(2.5, "opening Quest Mode")
            return

        if match_roi(screen, tmpls, "quest_repeat_final", threshold=0.80):
            self.quest_miss_count = 0
            self.state.set_screen("quest_repeat", "repeat_quest")
            self._emit("QUEST: reward screen -> repeating quest")
            if self.safe_press("quest_repeat"):
                self.state.bump_stat("quests_claimed")
                self._wait_while_loading(6.0)
                self._sleep_jittered(1.5, "repeating quest")
            return

        if match_roi(screen, tmpls, "quest_claim_final", threshold=0.90):
            self.quest_miss_count = 0
            self.state.set_screen("quest_claim", "claim_rewards")
            self._emit("QUEST: claiming rewards")
            if not self.safe_press("quest_claim"):
                return
            self._wait_while_loading(6.0)
            for _ in range(10):
                if self.stopped or self.wake_event.is_set():
                    return
                self.wake_event.wait(1.0)
                if self.wake_event.is_set():
                    return
                repeat_screen = decode_png(self.ctrl.screencap())
                if is_darkened_overlay(repeat_screen):
                    self._handle_darkened_error(repeat_screen)
                    return
                if match_roi(repeat_screen, tmpls, "quest_repeat_final", threshold=0.80):
                    self.state.set_screen("quest_repeat", "repeat_quest")
                    self._emit("QUEST: repeating quest")
                    if self.safe_press("quest_repeat"):
                        self.state.bump_stat("quests_claimed")
                        self._sleep_jittered(2.5, "repeating quest")
                    return
            self._emit("QUEST: REPEAT not found (10s) -> back")
            if self.safe_press("back_button"):
                self._sleep_jittered(2.5, "returning to quest map")
            return

        if match_roi(screen, tmpls, "quest_map", threshold=0.85):
            self.quest_miss_count = 0
            ready_tower = None
            for tmpl_name, ctrl_name, roi_box, diamond_box, flame_box in TOWER_CHECKS:
                if tmpl_name not in tmpls:
                    continue
                if has_green_flame(screen, flame_box):
                    self.tower_states[ctrl_name] = "ONGOING"
                    continue
                roi = crop_norm(screen, roi_box)
                if match_template(roi, tmpls[tmpl_name]) and has_bright_yellow(screen, diamond_box):
                    self.tower_states[ctrl_name] = "READY"
                    if ready_tower is None:
                        ready_tower = ctrl_name
                else:
                    self.tower_states[ctrl_name] = "ONGOING"

            if ready_tower is not None:
                self.state.set_screen("quest_map", f"open_{ready_tower}")
                self._emit(f"QUEST: {ready_tower} ready -> opening")
                if self.safe_press(ready_tower):
                    self._sleep_jittered(2.0, f"opening {ready_tower}")
                return

            self.state.set_screen("quest_map", "quests_ongoing")
            if (
                self.mode == "MAIN_MODE"
                and self.state.main_tasks["packs"]
                and self.state.pack_cooldown_remaining() <= 0
            ):
                self._emit("MAIN: Free Packs due -> switching to Packs")
                return
            if self.state.auto_ads and self.state.ad_cooldown_remaining() <= 0:
                if self.mode == "MAIN_MODE":
                    self._return_to_main = True
                self._emit(f"{self.mode}: Auto-Ads due -> switching to AD_MODE")
                self.set_mode("AD_MODE")
                return

            self._emit("QUEST: quests ongoing")
            self._sleep_jittered(random.uniform(30, 60), "quests ongoing")
            return

        if (
            match_roi(screen, tmpls, "ad_watch_screen", threshold=0.85)
            or match_roi(screen, tmpls, "ad_mystery_pack", threshold=0.85)
            or match_roi(screen, tmpls, "free_rewards_store", threshold=0.85)
        ):
            self.quest_miss_count = 0
            self.state.set_screen("ads_or_store", "go_home")
            self._emit("QUEST: on ads/store screen -> going Home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.5, "going to Home")
            return

        if self._check_learned(screen):
            self.quest_miss_count = 0
            return

        self.quest_miss_count += 1
        if self.quest_miss_count < 2:
            self.state.set_screen("unknown", "confirm_unknown")
            self._emit("QUEST: unknown screen (1/2) -> waiting")
            self._sleep_jittered(2.5, "confirming unknown screen")
            return

        self.quest_miss_count = 0
        if self._try_back_to_home(5):
            return
        self.state.set_screen("unknown", "ask_openrouter")
        self.state.bump_stat("llm_calls")
        self._emit(f"QUEST: unknown screen -> asking OpenRouter ({screen.shape[1]}x{screen.shape[0]})")
        self._handle_vision_action(ask_openrouter(screen), screen=screen)
        self._sleep_jittered(2.5, "handling unknown screen")

    def step_ad(self):
        focus = self.ctrl.get_current_focus()
        self._emit("AD: capturing screen")
        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "errors/retry_connection_final",
                "home_quest",
                "home_free_rewards",
                "free_rewards_store",
                "ad_earn_free",
                "ad_watch_screen",
                "ad_mystery_pack",
                "ad_watch_btn_final",
                "quest_map",
                "add_to_kollection_final",
                "skip_all_final",
                "fuse_final",
            ],
            screen_size=(w, h),
        )

        if match_roi(screen, tmpls, "ad_watch_screen", threshold=0.85) and is_mystery_pack_greyed_out(screen):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            self.state.set_screen("watch_ad_cooldown", "mystery_pack_greyed")
            self._read_and_save_ad_cooldown(screen)
            self._emit("AD: step 10 greyed out (ads done) -> home")
            if self.safe_press("home_button"):
                next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
                self.set_mode(next_mode)
                self._sleep_jittered(2.5, f"returning to {next_mode}")
            return

        if match_roi(screen, tmpls, "ad_watch_btn_final", threshold=0.85):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            self.state.set_screen("watch_ad", "tap_watch_ad")
            self._emit("AD: WATCH AD found -> tapping")
            self._watch_single_ad("ad_watch_btn", screen, tmpls, return_to_game=False)
            return

        if match_roi(screen, tmpls, "ad_watch_screen", threshold=0.85) or match_roi(
            screen, tmpls, "ad_mystery_pack", threshold=0.85
        ):
            self.ad_llm_calls = 0
            self.ad_no_btn_count += 1
            if self.ad_no_btn_count < 2:
                self.state.set_screen("watch_ad_wait", "wait_watch_btn")
                self._emit("AD: watch screen without WATCH AD (1/2) -> waiting")
                self._sleep_jittered(2.5, "waiting for WATCH AD")
                return
            self.ad_no_btn_count = 0
            self.state.set_screen("watch_ad_cooldown", "ad_cooldown_done")
            self._read_and_save_ad_cooldown(screen)
            self._emit("AD: no WATCH AD button (cooldown/done) -> home")
            if self.safe_press("home_button"):
                next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
                self.set_mode(next_mode)
                self._sleep_jittered(2.5, f"returning to {next_mode}")
            return

        if match_roi(screen, tmpls, "free_rewards_store", threshold=0.85):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            if "ad_earn_free" in tmpls:
                matched, loc = match_template_loc(screen, tmpls["ad_earn_free"], threshold=0.85)
                if matched:
                    mx, my = loc
                    sx, sy = w / 1920.0, h / 1080.0
                    tx = min(0.95, (mx + 170 * sx) / w)
                    ty = min(0.95, (my + 220 * sy) / h)
                    self.state.set_screen("free_rewards_store", "open_earn_free")
                    self._emit("AD: EARN FREE found -> tapping")
                    if self.safe_tap_norm(tx, ty, label="EARN FREE"):
                        self._sleep_jittered(2.5, "opening Earn Free ads")
                    return
            self.state.set_screen("free_rewards_store", "scroll_store")
            self._emit("AD: scrolling store right-to-left")
            self.ctrl.swipe_norm(0.85, 0.55, 0.25, 0.55, 400)
            self._sleep_jittered(1.5, "scrolling Free Rewards")
            return

        if match_roi(screen, tmpls, "home_quest", threshold=0.85):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            self._tap_free_rewards_banner(screen, tmpls, prefix="AD")
            return

        if match_roi(screen, tmpls, "quest_map", threshold=0.85):
            self.ad_llm_calls = 0
            self.ad_no_btn_count = 0
            self.state.set_screen("quest_map", "go_home")
            self._emit("AD: on quest map -> tapping home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.5, "going to Home")
            return

        if self._check_learned(screen):
            self.ad_llm_calls = 0
            return

        if self.ad_llm_calls >= 12:
            self.state.set_screen("ad_stuck", "go_back_cap")
            self._emit("AD: max LLM calls (12) -> back")
            self.ctrl.press("go_back")
            self.ad_llm_calls = 0
            self._sleep_jittered(3.0, "recovering from ad")
            return

        self.ad_llm_calls += 1
        self.state.set_screen("ad_or_unknown", "ask_openrouter")
        self.state.bump_stat("llm_calls")
        self._emit(f"AD: calling OpenRouter ({self.ad_llm_calls}/12, {w}x{h})")
        self._handle_vision_action(ask_openrouter(screen), screen=screen)
        self._sleep_jittered(5.0, "ad poll")

    def _step_autobattle_fight(self, screen, tmpls, prefix="FIGHT", on_win=None, can_fight=True):
        if match_roi(screen, tmpls, "battle/battle_win_continue_final", threshold=0.80):
            if is_defeat_banner(screen):
                self.state.set_screen("battle_defeat", "defeat_stop")
                self._emit(f"{prefix}: DEFEAT detected -> stopping & alerting!")
                self._play_alert()
                self.set_mode("IDLE")
                return "defeat"
            self.state.set_screen("battle_win", "tap_continue_x2")
            self._emit(f"{prefix}: YOU WIN -> tapping Continue (x2)")
            if self.safe_press("battle_win_continue"):
                self.safe_press("battle_win_continue")
                self._wait_while_loading(5.0)
                self._claim_rewards_loop(4)
                if on_win is not None:
                    on_win()
                self._sleep_jittered(1.5, "advancing battle")
            return "win"

        if match_roi(screen, tmpls, "battle/battle_not_auto", threshold=0.80):
            self.state.set_screen("battle_fight", "enable_auto_x2")
            self._emit(f"{prefix}: AUTO off -> tapping twice (0.5s) for >>")
            if self.safe_press("battle_auto_btn", min_delay=0.5):
                self.safe_press("battle_auto_btn")
                self._sleep_jittered(2.0, "starting >> auto battle")
            return "auto_on"

        if match_roi(screen, tmpls, "battle/battle_on_auto", threshold=0.80):
            self.state.set_screen("battle_fight", "auto_battling")
            self._emit(f"{prefix}: >> auto active -> waiting")
            self._sleep_jittered(3.0, "auto-battling")
            return "auto_wait"

        if match_roi(screen, tmpls, "battle/recharge_team_final", threshold=0.80) or match_roi(
            screen, tmpls, "battle/recharge_souls_final", threshold=0.75
        ):
            if self.state.spend_souls_recharge and match_roi(screen, tmpls, "battle/recharge_souls_final", threshold=0.75):
                self.state.set_screen("battle_recharge", "tap_recharge_souls")
                self._emit(f"{prefix}: out of stamina -> RECHARGE 3 Souls")
                if self.safe_press("battle_recharge_souls"):
                    self._sleep_jittered(2.0, "recharging with 3 souls")
                return "recharged"
            if match_roi(screen, tmpls, "battle/recharge_team_final", threshold=0.80):
                self.state.set_screen("battle_recharge", "tap_recharge_team")
                self._emit(f"{prefix}: out of stamina -> RECHARGE TEAM (watching 1 ad)")
                self._watch_single_ad("battle_recharge_team", screen, tmpls, return_to_game=True)
                return "recharged"

        if match_roi(screen, tmpls, "battle/tower_refresh_ad_final", threshold=0.80):
            self.state.set_screen("tower_refresh", "tap_tower_refresh_ad")
            self._emit(f"{prefix}: out of tower attempts -> REFRESH AD (watching 1 ad)")
            self._watch_single_ad("tower_refresh_ad", screen, tmpls, return_to_game=True)
            return "recharged"

        if can_fight:
            matched_fight, fight_pos = match_roi_center(screen, tmpls, "battle/battle_fight_btn_final", threshold=0.85)
            if not matched_fight:
                matched_fight, fight_pos = match_roi_center(
                    screen, tmpls, "battle/challenge_fight_btn", threshold=0.80
                )
            if not matched_fight:
                matched_fight, fight_pos = match_roi_center(
                    screen, tmpls, "battle/tower_fight_final", threshold=0.80
                )
            if matched_fight:
                self.state.set_screen("battle_team", "tap_fight")
                self._emit(f"{prefix}: tapping FIGHT")
                if self.safe_tap_norm(fight_pos[0], fight_pos[1], label="FIGHT"):
                    self._wait_while_loading(12.0)
                    self._sleep_jittered(1.5, "entering fight")
                return "fight"

        return None

    def step_battle(self):
        focus = self.ctrl.get_current_focus()
        self._emit("BATTLE: capturing screen")
        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "errors/retry_connection_final",
                "add_to_kollection_final",
                "skip_all_final",
                "fuse_final",
                "home_quest",
                "quest_map",
                "ad_watch_btn_final",
                "ad_watch_screen",
                "ad_mystery_pack",
                "battle/home_battle",
                "battle/battle_map",
                "battle/battle_fight_btn_final",
                "battle/battle_presets_header",
                "battle/battle_c_silver_preset",
                "battle/battle_not_auto",
                "battle/battle_on_auto",
                "battle/battle_win_continue_final",
                "battle/recharge_team_final",
                "battle/recharge_souls_final",
            ],
            screen_size=(w, h),
        )

        fight_res = self._step_autobattle_fight(
            screen, tmpls, prefix="BATTLE", can_fight=self._battle_preset_loaded
        )
        if fight_res is not None:
            if fight_res in ("win", "auto_on", "auto_wait", "recharged", "fight"):
                self.state.in_battle_tower = True
            return

        if match_roi(screen, tmpls, "battle/battle_presets_header", threshold=0.85):
            matched, pos = match_roi_center(screen, tmpls, "battle/battle_c_silver_preset", threshold=0.80)
            if matched:
                self._battle_preset_loaded = True
                self.state.set_screen("battle_presets", "select_c_silver")
                self._emit("BATTLE: C Silver preset found -> tapping")
                if self.safe_tap_norm(pos[0], pos[1], label="C Silver preset"):
                    self._sleep_jittered(1.5, "loading C Silver")
            else:
                self.state.set_screen("battle_presets", "scroll_presets")
                self._emit("BATTLE: scrolling presets down")
                self.ctrl.swipe_norm(0.25, 0.78, 0.25, 0.22, 350)
                self._sleep_jittered(1.2, "finding C Silver")
            return

        if match_roi(screen, tmpls, "battle/battle_fight_btn_final", threshold=0.85):
            self.state.in_battle_tower = True
            self.state.set_screen("battle_team", "open_load_preset")
            self._emit("BATTLE: mandatory LOAD PRESET before fight")
            if self.safe_press("battle_load_preset"):
                self._sleep_jittered(1.5, "opening presets")
            return

        if match_roi(screen, tmpls, "battle/battle_map", threshold=0.85):
            if self.state.in_battle_tower:
                self.state.in_battle_tower = False
                self.state.battle_towers_done += 1
                self.state.bump_stat("battle_towers")
                if self.mode == "DAILY_MODE":
                    rem = max(0, self.state.daily_tasks["battle"]["remaining"] - 1)
                    self.state.daily_tasks["battle"]["remaining"] = rem
                    self.state.save()
                self._emit(
                    f"BATTLE: tower {self.state.battle_towers_done}/{self.state.battle_tower_target} complete!"
                )
            done_battle = (
                self.state.daily_tasks["battle"]["remaining"] <= 0
                if self.mode == "DAILY_MODE"
                else self.state.battle_towers_done >= self.state.battle_tower_target
            )
            if done_battle:
                self.state.battle_towers_done = 0
                self.state.set_screen("battle_map", "battle_towers_done")
                self._emit("BATTLE: target towers complete -> Home")
                if self.safe_press("home_button"):
                    if self.mode == "BATTLE_MODE":
                        self.set_mode("QUEST_MODE")
                    self._sleep_jittered(2.5, "returning Home")
                return
            self.state.in_battle_tower = True
            self.state.set_screen("battle_map", "open_tower_1")
            self._emit("BATTLE: opening 1st tower")
            if self.safe_press("battle_tower_1"):
                self._sleep_jittered(2.0, "opening tower 1")
            return

        if match_roi(screen, tmpls, "battle/home_battle", threshold=0.85):
            self.state.set_screen("home", "open_battle_mode")
            self._emit("BATTLE: home screen -> opening Battle Mode")
            if self.safe_press("home_battle"):
                self._sleep_jittered(2.5, "opening Battle Mode")
            return

        if match_roi(screen, tmpls, "quest_map", threshold=0.85):
            self.state.set_screen("quest_map", "go_home")
            self._emit("BATTLE: on quest map -> tapping home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.5, "going to Home")
            return

        if self._check_learned(screen):
            self.battle_miss_count = 0
            return

        self.battle_miss_count += 1
        if self.battle_miss_count >= 2:
            self.battle_miss_count = 0
            if self._try_back_to_home(5):
                return

        self.state.set_screen("battle_unknown", "wait")
        self._emit("BATTLE: unknown/transition screen -> waiting")
        self._sleep_jittered(2.0, "waiting for battle screen")

    def step_packs(self):
        focus = self.ctrl.get_current_focus()
        self._emit("PACKS: capturing screen")
        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "home_quest",
                "home_free_rewards",
                "free_rewards_store",
                "quest_map",
                "daily/free_packs_tab",
                "daily/pack_dice",
                "daily/pack_open_free_final",
            ],
            screen_size=(w, h),
        )

        if match_roi(screen, tmpls, "daily/pack_dice", threshold=0.80) or match_roi(
            screen, tmpls, "daily/pack_open_free_final", threshold=0.80
        ):
            self.state.set_screen("pack_open", "open_free_pack")
            self._emit("PACKS: pack dice screen -> tapping FREE")
            if self.safe_press("pack_open_free"):
                self._wait_while_loading(8.0)
                self._claim_rewards_loop(8)
                rem = max(0, self.state.daily_tasks["bronze_pack"]["remaining"] - 1)
                self.state.daily_tasks["bronze_pack"]["remaining"] = rem
                self.state.save()
                self._emit(f"PACKS: opened pack (left={rem})")
            return

        if match_roi(screen, tmpls, "free_rewards_store", threshold=0.85):
            if match_roi(screen, tmpls, "daily/free_packs_tab", threshold=0.80):
                if not is_region_greyed_out(screen, (0.26, 0.35, 0.56, 0.65)):
                    self.state.set_screen("free_packs", "open_daily_pack")
                    self._emit("PACKS: DAILY GIFT PACK ready -> tapping")
                    if self.safe_press("daily_pack_free"):
                        self._sleep_jittered(2.0, "opening Daily Gift Pack")
                    return
                if not is_region_greyed_out(screen, (0.62, 0.35, 0.92, 0.65)):
                    self.state.set_screen("free_packs", "open_bronze_pack")
                    self._emit("PACKS: BRONZE PACK ready -> tapping")
                    if self.safe_press("bronze_pack_free"):
                        self._sleep_jittered(2.0, "opening Bronze Pack")
                    return
                self.state.bump_stat("llm_calls")
                daily_sec, bronze_sec = ask_pack_cooldown_seconds(screen)
                next_sec = min(daily_sec, bronze_sec)
                self.state.set_pack_cooldown_seconds(daily_sec, bronze_sec)
                self.state.daily_tasks["bronze_pack"]["remaining"] = 0
                self.state.save()
                self._emit(
                    f"PACKS: no FREE packs left (daily={format_duration(daily_sec)}, "
                    f"bronze={format_duration(bronze_sec)}, next={format_duration(next_sec)}) -> Home"
                )
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.0, "returning Home")
                return
            self.state.set_screen("free_packs", "open_packs_tab")
            self._emit("PACKS: tapping FREE PACKS tab")
            if self.safe_press("free_packs_tab"):
                self._sleep_jittered(2.0, "opening Free Packs tab")
            return

        if match_roi(screen, tmpls, "home_quest", threshold=0.85):
            self._tap_free_rewards_banner(screen, tmpls, prefix="PACKS")
            return

        if match_roi(screen, tmpls, "quest_map", threshold=0.85):
            self.state.set_screen("quest_map", "go_home")
            self._emit("PACKS: on quest map -> tapping home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.5, "going to Home")
            return

        if self._check_learned(screen):
            return

        if self._try_back_to_home(5):
            return
        self._sleep_jittered(2.0, "waiting for packs screen")

    def step_quick_battle(self):
        focus = self.ctrl.get_current_focus()
        if self.ctrl.game_package not in focus:
            self._emit("QB: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "home_quest",
                "quest_map",
                "qb/realm_klash_screen",
                "qb/quick_battle_menu",
                "qb/quick_battle_fight",
                "qb/preset_a_general",
                "battle/battle_presets_header",
                "battle/battle_not_auto",
                "battle/battle_on_auto",
                "battle/battle_win_continue_final",
                "battle/recharge_team_final",
                "battle/recharge_souls_final",
            ],
            screen_size=(w, h),
        )

        def _on_qb_win():
            if self._qb_in_fight:
                self._qb_in_fight = False
                rem = max(0, self.state.daily_tasks["quick_battle"]["remaining"] - 1)
                self.state.daily_tasks["quick_battle"]["remaining"] = rem
                self.state.save()
                self._emit(f"QB: battle complete (left={rem})")

        qb_res = self._step_autobattle_fight(
            screen, tmpls, prefix="QB", on_win=_on_qb_win, can_fight=False
        )
        if qb_res is not None:
            self._qb_miss_count = 0
            if qb_res in ("auto_on", "auto_wait"):
                self._qb_in_fight = True
            return

        if match_roi(screen, tmpls, "battle/battle_presets_header", threshold=0.85):
            self._qb_miss_count = 0
            matched, pos = match_roi_center(screen, tmpls, "qb/preset_a_general", threshold=0.80)
            if matched:
                self._qb_preset_loaded = True
                self.state.set_screen("qb_presets", "select_a_general")
                self._emit("QB: 'A General' preset found -> tapping")
                if self.safe_tap_norm(pos[0], pos[1], label="A General preset"):
                    self._sleep_jittered(1.5, "loading A General")
            else:
                self.state.set_screen("qb_presets", "scroll_up")
                self._emit("QB: scrolling presets up for 'A General'")
                self.ctrl.swipe_norm(0.25, 0.30, 0.25, 0.78, 350)
                self._sleep_jittered(1.2, "finding A General")
            return

        if match_roi(screen, tmpls, "qb/quick_battle_fight", threshold=0.80):
            self._qb_miss_count = 0
            if self._qb_preset_loaded:
                self._qb_in_fight = True
                self.state.set_screen("qb_team", "tap_fight")
                self._emit("QB: 'A General' loaded -> FIGHT")
                if self.safe_press("battle_fight_btn"):
                    self._wait_while_loading(12.0)
                    self._sleep_jittered(1.5, "entering quick battle")
            else:
                self.state.set_screen("qb_team", "open_load_preset")
                self._emit("QB: mandatory LOAD PRESET before fight")
                if self.safe_press("battle_load_preset"):
                    self._sleep_jittered(1.5, "opening presets")
            return

        if match_roi(screen, tmpls, "qb/quick_battle_menu", threshold=0.80):
            self._qb_miss_count = 0
            if self._qb_in_fight:
                self._qb_in_fight = False
                rem = max(0, self.state.daily_tasks["quick_battle"]["remaining"] - 1)
                self.state.daily_tasks["quick_battle"]["remaining"] = rem
                self.state.save()
                self._emit(f"QB: battle complete (left={rem})")
            if self.state.daily_tasks["quick_battle"]["remaining"] <= 0:
                self._qb_preset_loaded = False
                self.state.set_screen("qb_menu", "qb_done")
                self._emit("QB: Quick Battles complete -> Home")
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.5, "returning Home")
                return
            self.state.set_screen("qb_menu", "open_1_battle")
            self._emit("QB: selecting 1 BATTLE")
            if self.safe_press("qb_1_battle"):
                self._sleep_jittered(2.0, "opening 1 Battle")
            return

        if match_roi(screen, tmpls, "qb/realm_klash_screen", threshold=0.80):
            self._qb_miss_count = 0
            if self.state.daily_tasks["quick_battle"]["remaining"] <= 0:
                self._qb_preset_loaded = False
                self.state.set_screen("realm_klash", "qb_done")
                self._emit("QB: Quick Battles complete -> Home")
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.5, "returning Home")
                return
            self.state.set_screen("realm_klash", "open_quick_battle")
            self._emit("QB: REALM KLASH -> tapping QUICK BATTLE")
            if self.safe_press("qb_quick_battle"):
                self._sleep_jittered(2.0, "opening Quick Battle")
            return

        if match_roi(screen, tmpls, "home_quest", threshold=0.85):
            self._qb_miss_count = 0
            if self.state.daily_tasks["quick_battle"]["remaining"] <= 0:
                self._qb_preset_loaded = False
                return
            self.state.set_screen("home", "open_realm_klash")
            self._emit("QB: Home -> tapping REALM KLASH")
            if self.safe_press("home_realm_klash"):
                self._sleep_jittered(2.5, "opening Realm Klash")
            return

        if match_roi(screen, tmpls, "quest_map", threshold=0.85):
            self._qb_miss_count = 0
            self.state.set_screen("quest_map", "go_home")
            self._emit("QB: on quest map -> tapping home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.5, "going to Home")
            return

        if self._check_learned(screen):
            self._qb_miss_count = 0
            return

        self._qb_miss_count += 1
        if self._qb_miss_count >= 3:
            self._qb_miss_count = 0
            if self._try_back_to_home(5):
                return
        self._sleep_jittered(2.0, "waiting for quick battle screen")

    def step_loop_fight(self):
        focus = self.ctrl.get_current_focus()
        if self.ctrl.game_package not in focus:
            self._emit("LOOP_FIGHT: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "battle/battle_fight_btn_final",
                "battle/challenge_fight_btn",
                "battle/tower_fight_final",
                "battle/tower_refresh_ad_final",
                "battle/battle_not_auto",
                "battle/battle_on_auto",
                "battle/battle_win_continue_final",
                "battle/recharge_team_final",
                "battle/recharge_souls_final",
            ],
            screen_size=(w, h),
        )

        res = self._step_autobattle_fight(screen, tmpls, prefix="LOOP_FIGHT", can_fight=True)
        if res is not None:
            return
        if self._check_learned(screen, buckets=("error", "game")):
            return
        self._sleep_jittered(1.5, "waiting for fight screen")

    def step_daily(self):
        dt = self.state.daily_tasks
        if dt["battle"]["enabled"] and dt["battle"]["remaining"] > 0:
            self.step_battle()
            return
        if dt["quick_battle"]["enabled"] and dt["quick_battle"]["remaining"] > 0:
            self.step_quick_battle()
            return
        self._emit("DAILY: one-time tasks finished -> MAIN_MODE")
        self.set_mode("MAIN_MODE")

    def step_main(self):
        mt = self.state.main_tasks
        if mt["packs"] and self.state.pack_cooldown_remaining() <= 0:
            self.step_packs()
            return
        if mt["quests"]:
            self.step_quest()
            return
        if self.state.auto_ads and self.state.ad_cooldown_remaining() <= 0:
            self._return_to_main = True
            self._emit("MAIN: Auto-Ads due -> switching to AD_MODE")
            self.set_mode("AD_MODE")
            return
        if mt["login"]:
            self._emit("MAIN: Login task not implemented yet")
        self._sleep_jittered(15.0, "waiting for next main task")

    def step_check_timers(self):
        focus = self.ctrl.get_current_focus()
        if self.ctrl.game_package not in focus:
            self._emit("TIMERS: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = decode_png(self.ctrl.screencap())
        if self._guard_screen(screen, focus=focus):
            return
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "home_quest",
                "home_free_rewards",
                "free_rewards_store",
                "daily/free_packs_tab",
                "ad_earn_free",
                "ad_watch_screen",
                "ad_mystery_pack",
                "quest_map",
            ],
            screen_size=(w, h),
        )

        if self._timer_checked_packs and self._timer_checked_ads:
            if match_roi(screen, tmpls, "home_quest", threshold=0.85):
                self._emit("TIMERS: Ads & Packs timers updated -> MAIN_MODE")
                self.set_mode("MAIN_MODE")
                return
            self._emit("TIMERS: returning Home")
            if self.safe_press("home_button"):
                self._sleep_jittered(2.0, "returning Home")
            return

        if not self._timer_checked_packs:
            if match_roi(screen, tmpls, "free_rewards_store", threshold=0.85):
                if match_roi(screen, tmpls, "daily/free_packs_tab", threshold=0.80):
                    daily_ready = not is_region_greyed_out(screen, (0.26, 0.35, 0.56, 0.65))
                    bronze_ready = not is_region_greyed_out(screen, (0.62, 0.35, 0.92, 0.65))
                    if daily_ready and bronze_ready:
                        daily_sec, bronze_sec = 0, 0
                    else:
                        self.state.bump_stat("llm_calls")
                        daily_sec, bronze_sec = ask_pack_cooldown_seconds(screen)
                        if daily_ready:
                            daily_sec = 0
                        if bronze_ready:
                            bronze_sec = 0
                    self.state.set_pack_cooldown_seconds(daily_sec, bronze_sec)
                    self._timer_checked_packs = True
                    self._emit(
                        f"TIMERS: Packs (daily={format_duration(daily_sec)}, bronze={format_duration(bronze_sec)}) -> checking Ads"
                    )
                    if self.safe_press("free_rewards_tab"):
                        self._sleep_jittered(1.5, "switching to Free Rewards tab")
                    return
                self._emit("TIMERS: tapping FREE PACKS tab")
                if self.safe_press("free_packs_tab"):
                    self._sleep_jittered(2.0, "opening Free Packs tab")
                return
            if match_roi(screen, tmpls, "home_quest", threshold=0.85):
                self._tap_free_rewards_banner(screen, tmpls, prefix="TIMERS")
                return
            if match_roi(screen, tmpls, "quest_map", threshold=0.85) or match_roi(
                screen, tmpls, "ad_watch_screen", threshold=0.85
            ):
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.0, "returning Home")
                return
        else:
            if match_roi(screen, tmpls, "ad_watch_screen", threshold=0.85) or match_roi(
                screen, tmpls, "ad_mystery_pack", threshold=0.85
            ):
                if is_mystery_pack_greyed_out(screen):
                    self._read_and_save_ad_cooldown(screen)
                else:
                    self.state.set_ad_cooldown_seconds(0)
                    self._emit("TIMERS: Ads are Ready")
                self._timer_checked_ads = True
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.0, "returning Home")
                return
            if match_roi(screen, tmpls, "free_rewards_store", threshold=0.85):
                if match_roi(screen, tmpls, "daily/free_packs_tab", threshold=0.80):
                    if self.safe_press("free_rewards_tab"):
                        self._sleep_jittered(1.5, "switching to Free Rewards tab")
                    return
                if "ad_earn_free" in tmpls:
                    matched, loc = match_template_loc(screen, tmpls["ad_earn_free"], threshold=0.85)
                    if matched:
                        mx, my = loc
                        sx, sy = w / 1920.0, h / 1080.0
                        tx = min(0.95, (mx + 170 * sx) / w)
                        ty = min(0.95, (my + 220 * sy) / h)
                        self._emit("TIMERS: EARN FREE found -> tapping")
                        if self.safe_tap_norm(tx, ty, label="EARN FREE"):
                            self._sleep_jittered(2.5, "opening Earn Free ads")
                        return
                self.ctrl.swipe_norm(0.85, 0.55, 0.25, 0.55, 400)
                self._sleep_jittered(1.5, "scrolling Free Rewards")
                return
            if match_roi(screen, tmpls, "home_quest", threshold=0.85):
                self._tap_free_rewards_banner(screen, tmpls, prefix="TIMERS")
                return
            if match_roi(screen, tmpls, "quest_map", threshold=0.85):
                if self.safe_press("home_button"):
                    self._sleep_jittered(2.0, "returning Home")
                return

        if self._check_learned(screen):
            return
        if self._try_back_to_home(5):
            return
        self._sleep_jittered(2.0, "waiting for timer screen")

    def run(self):
        self._emit(f"Started in {self.mode}")
        while not self.stopped:
            if self.paused or self.mode == "IDLE":
                self.wake_event.wait(0.25)
                self.wake_event.clear()
                continue
            try:
                if self.mode != "CHECK_TIMERS_MODE" and (
                    self.mode != "MAIN_MODE" or self.state.main_tasks.get("restart_game", True)
                ):
                    self._check_restart()
                if self.mode == "MAIN_MODE":
                    self.step_main()
                elif self.mode == "CHECK_TIMERS_MODE":
                    self.step_check_timers()
                elif self.mode == "AD_MODE":
                    self.step_ad()
                elif self.mode == "BATTLE_MODE":
                    self.step_battle()
                elif self.mode == "LOOP_FIGHT_MODE":
                    self.step_loop_fight()
                elif self.mode == "DAILY_MODE":
                    self.step_daily()
                elif self.mode == "QUEST_MODE":
                    self.step_quest()
            except Exception as exc:
                self._emit(f"Error: {exc}")
                time.sleep(5.0)


class BotHUD:
    BG = "#121110"
    PANEL = "#1C1A17"
    BTN = "#25221E"
    BTN_HOVER = "#302B24"
    BORDER = "#332D24"
    GOLD = "#D4A84B"
    GOLD_DARK = "#121110"
    GREEN = "#5FA874"
    CRIMSON = "#C94B4B"
    TEXT = "#EAE3D5"
    MUTED = "#9A9080"

    def __init__(self, mode="IDLE", serial=None):
        self.root = tk.Tk()
        self.root.geometry("680x620")
        self.root.minsize(640, 560)
        self.root.configure(bg=self.BG)

        self.bot = MKBot(mode=mode, on_status=self.push_status, serial=serial)
        self.root.title(f"MK Mobile Bot [{self.bot.ctrl.serial}]")

        self.mode_var = tk.StringVar(value=mode)
        self.status_var = tk.StringVar(value="Idle — toggle a mode to start")
        self.meta_var = tk.StringVar(value="Screen: unknown   Q:0  A:0  BT:0  E:0  AI:0")
        self.topmost_var = tk.BooleanVar(value=False)
        self.auto_ads_var = tk.BooleanVar(value=self.bot.state.auto_ads)
        self.spend_souls_var = tk.BooleanVar(value=self.bot.state.spend_souls_recharge)

        # Header
        hdr = tk.Frame(self.root, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1)
        hdr.pack(fill="x", padx=12, pady=(10, 8))
        hdr_in = tk.Frame(hdr, bg=self.PANEL)
        hdr_in.pack(fill="x", padx=12, pady=8)

        self.dot_lbl = tk.Label(hdr_in, text="●", fg=self.MUTED, bg=self.PANEL, font=("Segoe UI", 12))
        self.dot_lbl.pack(side="left", padx=(0, 6))
        tk.Label(
            hdr_in, text="MK Mobile Automation", fg=self.TEXT, bg=self.PANEL, font=("Bahnschrift", 12, "bold")
        ).pack(side="left")
        self._instance_map = {}
        self.instance_var = tk.StringVar(value=self.bot.ctrl.serial)
        self.instance_menu = tk.OptionMenu(hdr_in, self.instance_var, self.bot.ctrl.serial)
        self.instance_menu.config(
            bg="#26221A",
            fg=self.GOLD,
            activebackground=self.BTN_HOVER,
            activeforeground=self.GOLD,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=self.BORDER,
            font=("Consolas", 9),
            padx=6,
            pady=2,
            cursor="hand2",
        )
        self.instance_menu["menu"].config(
            bg=self.PANEL,
            fg=self.TEXT,
            activebackground=self.GOLD,
            activeforeground=self.GOLD_DARK,
            font=("Consolas", 9),
        )
        self.instance_menu.pack(side="left", padx=(10, 4))
        tk.Button(
            hdr_in,
            text="↻",
            command=self.scan_instances,
            bg=self.BTN,
            fg=self.TEXT,
            activebackground=self.BTN_HOVER,
            activeforeground=self.GOLD,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=2,
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            hdr_in,
            text="+ Win",
            command=self.spawn_instance_window,
            bg=self.BTN,
            fg=self.GREEN,
            activebackground=self.BTN_HOVER,
            activeforeground=self.GOLD,
            relief="flat",
            bd=0,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(4, 0))
        tk.Checkbutton(
            hdr_in,
            text="Pin on top",
            variable=self.topmost_var,
            command=self.toggle_topmost,
            fg=self.MUTED,
            bg=self.PANEL,
            selectcolor=self.BG,
            activebackground=self.PANEL,
            activeforeground=self.TEXT,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side="right")

        # Status + meta sub-bar
        sub = tk.Frame(hdr, bg="#171512")
        sub.pack(fill="x", padx=1, pady=(0, 1))
        tk.Label(
            sub, textvariable=self.status_var, fg=self.GOLD, bg="#171512", font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=12, pady=5)
        tk.Label(
            sub, textvariable=self.meta_var, fg=self.MUTED, bg="#171512", font=("Consolas", 8)
        ).pack(side="right", padx=12, pady=5)

        # Mode Toggle Bar
        mode_bar = tk.Frame(self.root, bg=self.BG)
        mode_bar.pack(fill="x", padx=12, pady=(0, 8))
        self.mode_buttons = {}
        mode_defs = (
            ("MAIN_MODE", "Main Loop"),
            ("QUEST_MODE", "Quest"),
            ("AD_MODE", "Ads"),
            ("DAILY_MODE", "Daily"),
            ("LOOP_FIGHT_MODE", "Loop Fight"),
        )
        for idx, (m_key, m_label) in enumerate(mode_defs):
            mode_bar.columnconfigure(idx, weight=1, uniform="mode")
            btn = tk.Button(
                mode_bar,
                text=m_label,
                command=lambda k=m_key: self.toggle_mode(k),
                bg=self.BTN,
                fg=self.TEXT,
                activebackground=self.GOLD,
                activeforeground=self.GOLD_DARK,
                relief="flat",
                bd=0,
                font=("Bahnschrift", 10, "bold"),
                pady=8,
                cursor="hand2",
                highlightthickness=1,
                highlightbackground=self.BORDER,
            )
            btn.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 6, 0))
            self.mode_buttons[m_key] = btn

        # Live Telemetry Grid (Towers + Timers)
        tele = tk.Frame(self.root, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1)
        tele.pack(fill="x", padx=12, pady=(0, 8))

        t_row = tk.Frame(tele, bg=self.PANEL)
        t_row.pack(fill="x", padx=10, pady=(7, 4))
        tk.Label(t_row, text="Towers", fg=self.MUTED, bg=self.PANEL, font=("Segoe UI", 8), width=7, anchor="w").pack(
            side="left"
        )
        self.tower_labels = {}
        for t_key, t_title in (("tower_11", "T11"), ("tower_14", "T14"), ("tower_17", "T17")):
            lbl = tk.Label(
                t_row, text=f"{t_title}: --", fg=self.MUTED, bg="#24211D", font=("Consolas", 9), padx=8, pady=2
            )
            lbl.pack(side="left", padx=(0, 6))
            self.tower_labels[t_key] = (t_title, lbl)

        tm_row = tk.Frame(tele, bg=self.PANEL)
        tm_row.pack(fill="x", padx=10, pady=(2, 8))
        tk.Label(tm_row, text="Timers", fg=self.MUTED, bg=self.PANEL, font=("Segoe UI", 8), width=7, anchor="w").pack(
            side="left"
        )
        self.timer_labels = {}
        for k, title in (("ads", "Ads"), ("daily", "Daily"), ("bronze", "Bronze"), ("restart", "Restart")):
            lbl = tk.Label(
                tm_row, text=f"{title}: --", fg=self.TEXT, bg="#24211D", font=("Consolas", 8), padx=7, pady=2
            )
            lbl.pack(side="left", padx=(0, 6))
            self.timer_labels[k] = (title, lbl)

        # Controls & Daily Tasks Panel
        ctrl = tk.Frame(self.root, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1)
        ctrl.pack(fill="x", padx=12, pady=(0, 8))

        opt_row = tk.Frame(ctrl, bg=self.PANEL)
        opt_row.pack(fill="x", padx=10, pady=(7, 4))
        tk.Checkbutton(
            opt_row,
            text="Auto-Ads in Quest",
            variable=self.auto_ads_var,
            command=self.toggle_auto_ads,
            fg=self.GREEN,
            bg=self.PANEL,
            selectcolor=self.BG,
            activebackground=self.PANEL,
            activeforeground=self.GREEN,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side="left")
        tk.Checkbutton(
            opt_row,
            text="Spend 3 Souls to Recharge",
            variable=self.spend_souls_var,
            command=self.toggle_spend_souls,
            fg=self.GOLD,
            bg=self.PANEL,
            selectcolor=self.BG,
            activebackground=self.PANEL,
            activeforeground=self.GOLD,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side="left", padx=(16, 0))

        tk.Frame(ctrl, bg=self.BORDER, height=1).pack(fill="x", padx=10, pady=4)

        main_row = tk.Frame(ctrl, bg=self.PANEL)
        main_row.pack(fill="x", padx=10, pady=(2, 4))
        tk.Label(
            main_row, text="Main:", fg=self.GOLD, bg=self.PANEL, font=("Segoe UI", 9, "bold"), width=6, anchor="w"
        ).pack(side="left")
        self.main_vars = {}
        for m_key, m_label in (
            ("packs", "Packs"),
            ("quests", "Quests"),
            ("login", "Login"),
            ("restart_game", "Restart Game"),
        ):
            m_var = tk.BooleanVar(value=self.bot.state.main_tasks[m_key])
            self.main_vars[m_key] = m_var
            tk.Checkbutton(
                main_row,
                text=m_label,
                variable=m_var,
                command=self.sync_main_inputs,
                fg=self.TEXT,
                bg=self.PANEL,
                selectcolor=self.BG,
                activebackground=self.PANEL,
                activeforeground=self.GOLD,
                font=("Segoe UI", 9),
                cursor="hand2",
            ).pack(side="left", padx=(0, 8))

        tk.Frame(ctrl, bg=self.BORDER, height=1).pack(fill="x", padx=10, pady=4)

        self.daily_vars = {}
        daily_defs = (
            ("battle", "Daily: Battle Mode Towers (6 towers)"),
            ("quick_battle", "Daily: Quick Battle (Realm Klash)"),
        )
        for key, label in daily_defs:
            cfg = self.bot.state.daily_tasks[key]
            en_var = tk.BooleanVar(value=cfg["enabled"])
            rem_var = tk.StringVar(value=str(cfg["remaining"]))
            self.daily_vars[key] = (en_var, rem_var)
            row = tk.Frame(ctrl, bg=self.PANEL)
            row.pack(fill="x", padx=10, pady=2)
            tk.Checkbutton(
                row,
                text=label,
                variable=en_var,
                command=self.sync_daily_inputs,
                fg=self.TEXT,
                bg=self.PANEL,
                selectcolor=self.BG,
                activebackground=self.PANEL,
                activeforeground=self.TEXT,
                font=("Segoe UI", 9),
                cursor="hand2",
            ).pack(side="left")
            tk.Button(
                row,
                text="+",
                command=lambda k=key: self.step_daily_count(k, 1),
                bg=self.BTN,
                fg=self.TEXT,
                activebackground=self.BTN_HOVER,
                activeforeground=self.GOLD,
                relief="flat",
                bd=0,
                width=2,
                font=("Consolas", 9, "bold"),
                cursor="hand2",
            ).pack(side="right")
            tk.Label(
                row,
                textvariable=rem_var,
                fg=self.GOLD,
                bg="#24211D",
                width=3,
                font=("Consolas", 9, "bold"),
            ).pack(side="right", padx=3)
            tk.Button(
                row,
                text="-",
                command=lambda k=key: self.step_daily_count(k, -1),
                bg=self.BTN,
                fg=self.TEXT,
                activebackground=self.BTN_HOVER,
                activeforeground=self.GOLD,
                relief="flat",
                bd=0,
                width=2,
                font=("Consolas", 9, "bold"),
                cursor="hand2",
            ).pack(side="right")
        tk.Frame(ctrl, bg=self.PANEL, height=4).pack(fill="x")

        # Utility Footer
        btn_row = tk.Frame(self.root, bg=self.BG)
        btn_row.pack(side="bottom", fill="x", padx=12, pady=(0, 10))
        btn_style = dict(
            bg=self.BTN,
            fg=self.TEXT,
            activebackground=self.BTN_HOVER,
            activeforeground=self.GOLD,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9),
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.pause_btn = tk.Button(btn_row, text="Pause", command=self.toggle_pause, **btn_style)
        self.pause_btn.pack(side="left")
        tk.Button(btn_row, text="Refresh", command=self.refresh_bot, **btn_style).pack(side="left", padx=(6, 0))
        self.timers_btn = tk.Button(
            btn_row, text="Check Timers", command=lambda: self.toggle_mode("CHECK_TIMERS_MODE"), **btn_style
        )
        self.timers_btn.pack(side="left", padx=(6, 0))
        tk.Button(btn_row, text="Restart Game", command=self.restart_game, **btn_style).pack(side="left", padx=(6, 0))
        tk.Button(btn_row, text="Clear", command=self.clear_log, **btn_style).pack(side="left", padx=(6, 0))
        tk.Button(btn_row, text="Copy Log", command=self.copy_log, **btn_style).pack(side="left", padx=(6, 0))
        tk.Button(
            btn_row,
            text="Quit",
            command=self.quit_bot,
            bg="#2E1B1B",
            fg=self.CRIMSON,
            activebackground=self.CRIMSON,
            activeforeground=self.TEXT,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="right")

        # Activity Log
        log_frame = tk.Frame(self.root, bg="#0D0C0B", highlightbackground=self.BORDER, highlightthickness=1)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        scroll = tk.Scrollbar(log_frame)
        scroll.pack(side="right", fill="y")
        self.log_box = tk.Text(
            log_frame,
            height=9,
            bg="#0D0C0B",
            fg=self.TEXT,
            borderwidth=0,
            padx=8,
            pady=6,
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            yscrollcommand=scroll.set,
        )
        self.log_box.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.log_box.yview)
        self.log_box.tag_config("img", foreground=self.GOLD)
        self.log_box.tag_config("err", foreground=self.CRIMSON)
        self.log_box.tag_config("wait", foreground="#7A7265")
        self.log_box.tag_config("ok", foreground=self.GREEN)

        self.scan_instances(silent=True)

        self.thread = threading.Thread(target=self.bot.run, daemon=True)
        self.thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.quit_bot)
        self.root.after(200, self.refresh_ui)
        self.root.mainloop()

    def sync_main_inputs(self):
        for key, var in self.main_vars.items():
            self.bot.state.main_tasks[key] = bool(var.get())
        self.bot.state.save()

    def sync_daily_inputs(self):
        for key, (en_var, rem_var) in self.daily_vars.items():
            self.bot.state.daily_tasks[key]["enabled"] = bool(en_var.get())
            try:
                val = max(0, int(rem_var.get().strip() or "0"))
            except ValueError:
                val = self.bot.state.daily_tasks[key]["remaining"]
            self.bot.state.daily_tasks[key]["remaining"] = val
        self.bot.state.save()

    def step_daily_count(self, key, delta):
        cur = max(0, self.bot.state.daily_tasks[key]["remaining"] + delta)
        self.bot.state.daily_tasks[key]["remaining"] = cur
        self.daily_vars[key][1].set(str(cur))
        self.bot.state.save()

    def toggle_mode(self, mode):
        if self.bot.mode == mode and not self.bot.paused:
            self.set_mode("IDLE")
            return
        if mode == "DAILY_MODE":
            self.sync_daily_inputs()
        elif mode == "MAIN_MODE":
            self.sync_main_inputs()
        self.set_mode(mode)

    def scan_instances(self, silent=False):
        items = discover_mumu_instances(self.bot.ctrl.adb_bin)
        cur_serial = self.bot.ctrl.serial
        if all(ser != cur_serial for _, ser in items):
            port_tag = cur_serial.split(":")[-1] if ":" in cur_serial else cur_serial
            items.insert(0, (f"Current ({port_tag})", cur_serial))
        self._instance_map = {lbl: ser for lbl, ser in items}
        menu = self.instance_menu["menu"]
        menu.delete(0, tk.END)
        cur_label = items[0][0]
        for lbl, ser in items:
            if ser == cur_serial:
                cur_label = lbl
            menu.add_command(label=lbl, command=lambda v=lbl: self.on_select_instance(v))
        self.instance_var.set(cur_label)
        if not silent:
            self.push_status(f"Detected {len(items)} instance(s): " + ", ".join(lbl for lbl, _ in items))

    def on_select_instance(self, label):
        self.instance_var.set(label)
        serial = self._instance_map.get(label)
        if not serial or serial == self.bot.ctrl.serial:
            return
        self.bot.switch_instance(serial)
        self.pause_btn.config(text="Pause", fg=self.TEXT)
        self.root.title(f"MK Mobile Bot [{serial}]")
        self.auto_ads_var.set(self.bot.state.auto_ads)
        self.spend_souls_var.set(self.bot.state.spend_souls_recharge)
        for key, var in self.main_vars.items():
            var.set(self.bot.state.main_tasks[key])
        for key, (en_var, rem_var) in self.daily_vars.items():
            cfg = self.bot.state.daily_tasks[key]
            en_var.set(cfg["enabled"])
            rem_var.set(str(cfg["remaining"]))

    def spawn_instance_window(self):
        cur_serial = self.bot.ctrl.serial
        target = next((ser for ser in self._instance_map.values() if ser != cur_serial), cur_serial)
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serial", target])
        self.push_status(f"Opened new HUD window for {target}")

    def toggle_topmost(self):
        self.root.attributes("-topmost", self.topmost_var.get())

    def toggle_auto_ads(self):
        self.bot.set_auto_ads(self.auto_ads_var.get())

    def toggle_spend_souls(self):
        self.bot.set_spend_souls(self.spend_souls_var.get())

    def push_status(self, msg):
        self.root.after(0, self._append_log, msg)

    def _append_log(self, msg):
        tag = None
        if "[img]" in msg:
            tag = "img"
        elif "Error:" in msg or "DEFEAT" in msg or "stuck" in msg:
            tag = "err"
        elif "waiting " in msg:
            tag = "wait"
        elif "complete" in msg or "YOU WIN" in msg or "Restart complete" in msg:
            tag = "ok"
        self.log_box.config(state="normal")
        if tag:
            self.log_box.insert(tk.END, msg + "\n", tag)
        else:
            self.log_box.insert(tk.END, msg + "\n")
        if int(self.log_box.index("end-1c").split(".")[0]) > 250:
            self.log_box.delete("1.0", "2.0")
        self.log_box.see(tk.END)
        self.log_box.config(state="disabled")

    def clear_log(self):
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", tk.END)
        self.log_box.config(state="disabled")

    def copy_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.log_box.get("1.0", tk.END).strip())

    def refresh_ui(self):
        active_mode = self.bot.mode
        for m_key, btn in self.mode_buttons.items():
            is_on = active_mode == m_key and not self.bot.paused
            btn.config(
                bg=self.GOLD if is_on else self.BTN,
                fg=self.GOLD_DARK if is_on else self.TEXT,
                highlightbackground=self.GOLD if is_on else self.BORDER,
            )
        t_on = active_mode == "CHECK_TIMERS_MODE" and not self.bot.paused
        self.timers_btn.config(
            bg=self.GOLD if t_on else self.BTN,
            fg=self.GOLD_DARK if t_on else self.TEXT,
        )

        if self.bot.paused:
            self.dot_lbl.config(fg=self.CRIMSON)
            self.status_var.set("Paused")
        elif active_mode == "IDLE":
            self.dot_lbl.config(fg=self.MUTED)
            self.status_var.set("Idle — toggle a mode to start")
        elif self.bot.wait_remaining > 0:
            self.dot_lbl.config(fg=self.GOLD)
            self.status_var.set(f"{active_mode.replace('_MODE', '')}: {self.bot.wait_remaining:.1f}s ({self.bot.wait_label})")
        else:
            self.dot_lbl.config(fg=self.GREEN)
            self.status_var.set(f"{active_mode.replace('_MODE', '')}: Active")

        ts = self.bot.state.tower_states
        for t_key, (t_title, lbl) in self.tower_labels.items():
            val = ts[t_key]
            fg = self.GREEN if val == "Ready" else (self.GOLD if val == "Ongoing" else self.MUTED)
            lbl.config(text=f"{t_title}: {val}", fg=fg)

        now = time.time()
        ad_txt = (
            format_hms(self.bot.state.ad_next_check_ts - now)
            if self.bot.state.ad_next_check_ts > 0
            else ("Ready" if self.bot.state.auto_ads else "Off")
        )
        dp_ts = self.bot.state.daily_pack_next_check_ts
        bp_ts = self.bot.state.bronze_pack_next_check_ts
        vals = {
            "ads": ad_txt,
            "daily": format_hms(dp_ts - now) if dp_ts > 0 else "--",
            "bronze": format_hms(bp_ts - now) if bp_ts > 0 else "--",
            "restart": format_hms(self.bot.state.next_restart_ts - now),
        }
        for k, (title, lbl) in self.timer_labels.items():
            v = vals[k]
            lbl.config(text=f"{title}: {v}", fg=self.GREEN if v == "Ready" else self.TEXT)

        st = self.bot.state.stats
        self.meta_var.set(
            f"{self.bot.state.current_screen}   "
            f"Q:{st['quests_claimed']}  A:{st['ads_watched']}  BT:{st['battle_towers']}  E:{st['errors_handled']}  AI:{st['llm_calls']}"
        )

        for d_key in ("battle", "quick_battle"):
            d_rem = str(self.bot.state.daily_tasks[d_key]["remaining"])
            if self.daily_vars[d_key][1].get() != d_rem:
                self.daily_vars[d_key][1].set(d_rem)

        if not self.bot.stopped:
            self.root.after(200, self.refresh_ui)

    def refresh_bot(self):
        self.bot.refresh()

    def restart_game(self):
        self.bot.manual_restart_game()

    def toggle_pause(self):
        self.bot.paused = not self.bot.paused
        self.pause_btn.config(
            text="Resume" if self.bot.paused else "Pause",
            fg=self.GOLD if self.bot.paused else self.TEXT,
        )
        self.push_status("Paused" if self.bot.paused else "Resumed")

    def set_mode(self, mode):
        self.pause_btn.config(text="Pause", fg=self.TEXT)
        self.bot.set_mode(mode)

    def quit_bot(self):
        self.bot.stopped = True
        self.bot.wake_event.set()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["idle", "main", "quest", "ad", "battle", "daily", "loop", "timers"], default="idle"
    )
    parser.add_argument("--serial", default=None, help="ADB serial (e.g. 127.0.0.1:16416)")
    parser.add_argument("--instance", type=int, default=None, help="MuMuPlayer instance number (1=16384, 2=16416, ...)")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    serial = args.serial
    if serial is None and args.instance is not None:
        serial = f"127.0.0.1:{16384 + 32 * max(0, args.instance - 1)}"
    mode_map = {
        "idle": "IDLE",
        "main": "MAIN_MODE",
        "quest": "QUEST_MODE",
        "ad": "AD_MODE",
        "battle": "BATTLE_MODE",
        "daily": "DAILY_MODE",
        "loop": "LOOP_FIGHT_MODE",
        "timers": "CHECK_TIMERS_MODE",
    }
    start_mode = mode_map[args.mode]
    if args.headless:
        MKBot(mode="QUEST_MODE" if start_mode == "IDLE" else start_mode, serial=serial).run()
    else:
        BotHUD(mode=start_mode, serial=serial)

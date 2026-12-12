import argparse
import os
import random
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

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
from learned_editor import LearnedEditor
from vision import (
    LEARNED_DIR,
    TEMPLATES_DIR,
    ask_ad_cooldown_seconds,
    ask_openrouter,
    ask_pack_cooldown_seconds,
    clear_template_cache,
    crop_norm,
    decode_png,
    find_tower_markers,
    SCREEN_ROIS,
    has_green_hue,
    is_darkened_overlay,
    is_defeat_banner,
    is_featureless,
    is_mystery_pack_greyed_out,
    is_region_greyed_out,
    load_templates,
    match_roi,
    match_roi_center,
    match_template,
    match_template_loc,
    screens_differ,
    set_match_logger,
    tower_number_at,
)


class ScreenObservation:
    def __init__(self, frame, focus, previous_screen="unknown"):
        self.frame = frame
        self.focus = focus
        self.previous_screen = previous_screen
        self.detected_screen = None
        self.action = None
        self.detections = {}
        self.refresh_required = False
        self.last_device_action = None
        self.job_stack = []

    def record(self, loop_name, screen_name, action):
        detection = (screen_name, action)
        self.detections[loop_name] = detection
        self.detected_screen, self.action = detection

    def replace_frame(self, frame, focus):
        self.frame = frame
        self.focus = focus
        self.detected_screen = None
        self.action = None
        self.detections.clear()
        self.refresh_required = False


class LoopHandoff:
    def __init__(self, next_job):
        self.next_job = next_job


DAILY_LOGIN_CARD_CENTERS = (
    (0.28, 0.39),
    (0.42, 0.39),
    (0.56, 0.39),
    (0.70, 0.39),
    (0.26, 0.67),
    (0.40, 0.67),
    (0.56, 0.67),
    (0.71, 0.67),
)


class LoopJob:
    UNKNOWN_SCREENS = {"unknown", "ad_or_unknown", "battle_unknown", "unknown_transition"}

    def __init__(self, bot, name, handler, recover_unknown=False):
        self.bot = bot
        self.name = name
        self.handler = handler
        self.recover_unknown = recover_unknown
        self.last_detected_screen = "unknown"
        self.last_observation = None
        self.unknown_count = 0
        self.back_attempts = 0
        self.last_recovery_frame = None
        self.last_recovery_action = None

    def reset_unknown_recovery(self):
        self.unknown_count = 0
        self.back_attempts = 0
        self.last_recovery_frame = None
        self.last_recovery_action = None

    def reset(self):
        self.last_detected_screen = "unknown"
        self.last_observation = None
        self.reset_unknown_recovery()

    def run(self, observation=None):
        is_top_level = observation is None
        if is_top_level:
            focus = self.bot.ctrl.get_current_focus()
            frame = decode_png(self.bot.ctrl.screencap())
            observation = ScreenObservation(frame, focus)
        if self.name in observation.job_stack:
            raise RuntimeError(f"Recursive loop handoff detected: {self.name}")
        observation.job_stack.append(self.name)

        previous_loop = self.bot._active_loop
        previous_observation = self.bot._active_observation
        previous_screen = observation.previous_screen
        observation.previous_screen = self.last_detected_screen
        self.bot._active_loop = self
        self.bot._active_observation = observation
        gen = getattr(self.bot, "_cancel_gen", 0)

        try:
            guarded = is_top_level and self.bot._guard_screen(
                observation.frame, focus=observation.focus
            )
            if getattr(self.bot, "_cancel_gen", 0) != gen:
                return observation
            result = None
            if not guarded:
                result = self.handler(observation)
            if getattr(self.bot, "_cancel_gen", 0) != gen:
                return observation
            if isinstance(result, LoopHandoff):
                if result.next_job not in self.bot.loop_jobs:
                    raise ValueError(f"Unknown loop handoff: {result.next_job}")
                if observation.refresh_required:
                    focus = self.bot.ctrl.get_current_focus()
                    frame = decode_png(self.bot.ctrl.screencap())
                    observation.replace_frame(frame, focus)
                    guarded = self.bot._guard_screen(frame, focus=focus)
                if not guarded and getattr(self.bot, "_cancel_gen", 0) == gen:
                    self.bot._run_loop(result.next_job, observation)
            if getattr(self.bot, "_cancel_gen", 0) != gen:
                return observation
            detection = observation.detections.get(self.name)
            if detection is None and observation.detected_screen is not None:
                detection = (observation.detected_screen, observation.action)
            if detection is not None:
                detected_screen, _ = detection
                if detected_screen in self.UNKNOWN_SCREENS:
                    if self.recover_unknown:
                        self.unknown_count += 1
                        if self.unknown_count >= 2:
                            self.bot._try_back_to_home(self, observation)
                else:
                    self.last_detected_screen = detected_screen
                    self.reset_unknown_recovery()
            elif self.recover_unknown:
                self.reset_unknown_recovery()
            return observation
        finally:
            self.last_observation = observation
            observation.previous_screen = previous_screen
            self.bot._active_loop = previous_loop
            self.bot._active_observation = previous_observation
            observation.job_stack.pop()


class MKBot:
    def __init__(self, mode="IDLE", on_status=None, serial=None):
        self.ctrl = DeviceController(serial=serial)
        self.state = BotState(path=state_path_for_serial(self.ctrl.serial))
        self.mode = mode
        self.on_status = on_status
        self.paused = False
        self.stopped = False
        self._cancel_gen = 0
        self.wake_event = threading.Event()
        self.wait_label = ""
        self.wait_remaining = 0.0
        self.tower_summary = "No map scan"
        self._last_tower_report = None
        self.ad_llm_calls = 0
        self._ad_cap_stage = 0
        self.ad_exit_hits = 0
        self.ad_no_btn_count = 0
        self._ad_prev_unknown_frame = None
        self._ad_unknown_static = 0
        self._qb_in_fight = False
        self._loop_fight_miss_streak = 0
        self._loading_since = None
        self._loading_previous_frame = None
        self._loading_motion_streak = 0
        self._restart_failed = False
        self._return_to_main = False
        self._timer_checked_packs = False
        self._timer_checked_ads = False
        self._daily_login_handled = False
        self._learned_fail_counts = {}
        self._last_img_log = ("", 0.0)
        self._active_loop = None
        self._active_observation = None
        self.state.screen_observer = self._record_screen_detection
        self.ctrl.action_observer = self._mark_observation_stale
        self.loop_jobs = {
            "main": LoopJob(self, "main", self.step_main),
            "timers": LoopJob(self, "timers", self.step_check_timers, recover_unknown=True),
            "ad": LoopJob(self, "ad", self.step_ad),
            "battle": LoopJob(self, "battle", self.step_battle, recover_unknown=True),
            "loop_fight": LoopJob(self, "loop_fight", self.step_loop_fight, recover_unknown=True),
            "daily": LoopJob(self, "daily", self.step_daily),
            "quest": LoopJob(self, "quest", self.step_quest, recover_unknown=True),
            "packs": LoopJob(self, "packs", self.step_packs, recover_unknown=True),
            "quick_battle": LoopJob(self, "quick_battle", self.step_quick_battle, recover_unknown=True),
        }
        self.mode_loops = {
            "MAIN_MODE": "main",
            "CHECK_TIMERS_MODE": "timers",
            "AD_MODE": "ad",
            "BATTLE_MODE": "battle",
            "LOOP_FIGHT_MODE": "loop_fight",
            "DAILY_MODE": "daily",
            "QUEST_MODE": "quest",
        }
        set_match_logger(self._on_template_match)

    def _record_screen_detection(self, screen_name, action):
        if screen_name not in LoopJob.UNKNOWN_SCREENS and screen_name not in {
            "loading_screen",
            "loading_spinner",
            "stuck_loading",
            "restarting",
            "ad_stuck",
            "ad_stuck_loading",
        }:
            self._restart_failed = False
        if self._active_observation is None:
            return
        loop_name = self._active_loop.name if self._active_loop is not None else "external"
        self._active_observation.record(loop_name, screen_name, action)

    def _mark_observation_stale(self, action):
        if self._active_observation is not None:
            self._active_observation.refresh_required = True
            self._active_observation.last_device_action = action

    def _run_loop(self, name, observation=None):
        return self.loop_jobs[name].run(observation)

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
        self._loop_fight_miss_streak = 0
        self.mode = mode
        loop_name = self.mode_loops.get(mode)
        if loop_name is not None:
            self.loop_jobs[loop_name].reset_unknown_recovery()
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
        self._qb_in_fight = False
        self._loop_fight_miss_streak = 0
        self.state.last_action = f"mode:{mode}"
        self.state.save()
        self.wake_event.set()
        self._emit(f"Switched to {mode}")
        if self.requires_team_setup(mode):
            self._emit(
                "Team setup reminder: the bot will use the currently selected team; it will not load presets"
            )

    def requires_team_setup(self, mode=None):
        mode = self.mode if mode is None else mode
        if mode in ("BATTLE_MODE", "LOOP_FIGHT_MODE"):
            return True
        if mode != "DAILY_MODE":
            return False
        return any(
            self.state.daily_tasks[key]["enabled"] and self.state.daily_tasks[key]["remaining"] > 0
            for key in ("battle", "quick_battle")
        )

    def _cancelled(self, gen=None):
        if self.stopped or self.paused:
            return True
        if gen is not None and getattr(self, "_cancel_gen", 0) != gen:
            return True
        return False

    def _cfg(self, section, key, default):
        settings = getattr(self.ctrl, "settings", None)
        if isinstance(settings, dict):
            sec = settings.get(section)
            if isinstance(sec, dict) and key in sec:
                return sec[key]
        return default

    def refresh(self):
        self._cancel_gen = getattr(self, "_cancel_gen", 0) + 1
        self.mode = "IDLE"
        self.paused = False
        self.ctrl._screen_size = None
        self.ctrl._display_id = None
        self.ctrl._sf_display_id = None
        self.ctrl._load_all_learned()
        self.ctrl.claiming_rules = self.ctrl._load_claiming_rules()
        self.ctrl.game_map = self.ctrl._load_game_map()
        if hasattr(self.ctrl, "_load_settings"):
            self.ctrl.settings = self.ctrl._load_settings()
        clear_template_cache()
        self.ad_llm_calls = 0
        self._ad_cap_stage = 0
        self.ad_exit_hits = 0
        self.ad_no_btn_count = 0
        self._ad_prev_unknown_frame = None
        self._ad_unknown_static = 0
        self._qb_in_fight = False
        self._loop_fight_miss_streak = 0
        self._learned_fail_counts.clear()
        self._daily_login_handled = False
        self._return_to_main = False
        self._timer_checked_packs = False
        self._timer_checked_ads = False
        self._loading_since = None
        self._loading_previous_frame = None
        self._loading_motion_streak = 0
        self._restart_failed = False
        self.state.in_battle_tower = False
        self.state.battle_towers_done = 0
        for loop in self.loop_jobs.values():
            loop.reset()
        self.tower_summary = "No map scan"
        self._last_tower_report = None
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.state.set_screen("unknown", "refresh")
        self.wake_event.set()
        self._emit("Refreshed -> reset to IDLE (all loops stopped)")

    def manual_restart_game(self):
        def _do():
            self._emit("Manual restart of game")
            self.ctrl.restart_game()
            self._loading_since = None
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
        self.state.screen_observer = self._record_screen_detection
        for loop in self.loop_jobs.values():
            loop.reset()
        self.tower_summary = "No map scan"
        self._last_tower_report = None
        self._qb_in_fight = False
        self._loop_fight_miss_streak = 0
        self._loading_since = None
        self._loading_previous_frame = None
        self._loading_motion_streak = 0
        self._restart_failed = False
        self._return_to_main = False
        self._timer_checked_packs = False
        self._timer_checked_ads = False
        self._daily_login_handled = False
        clear_template_cache()
        self.wake_event.set()
        self._emit(f"Switched instance -> {self.ctrl.serial}")

    def _sleep_jittered(self, base_sec, reason="next check"):
        gen = getattr(self, "_cancel_gen", 0)
        jitter = random.choice((-1, 1)) * random.uniform(0.4, 1.0)
        total = max(0.5, base_sec + jitter)
        self.wake_event.clear()
        self.wait_label = reason
        self.wait_remaining = total
        self._emit(f"{self.mode}: waiting {total:.1f}s ({reason})")
        end = time.monotonic() + total
        while not self._cancelled(gen) and time.monotonic() < end:
            if self.wake_event.is_set():
                break
            rem = max(0.0, end - time.monotonic())
            self.wait_remaining = rem
            self.wake_event.wait(min(0.25, rem))
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.wake_event.clear()

    def _prune_learned(self, bucket, key):
        self.ctrl.learned_screens.get(bucket, {}).pop(key, None)
        for fname in (f"{key}.png", f"{key}_full.png"):
            fpath = os.path.join(LEARNED_DIR, bucket, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass
        self._learned_fail_counts.pop(key, None)
        self.ctrl.save_learned_bucket(bucket, deleted_key=key)
        clear_template_cache()
        self._emit(f"Pruned ineffective learned [{bucket}] '{key}'")

    def _check_learned(self, screen, buckets=None):
        if self.ctrl.reload_learned_if_changed():
            clear_template_cache()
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
                if tname not in tmpls:
                    continue
                if is_featureless(tmpls[tname]):
                    self._prune_learned(bucket, key)
                    continue
                roi = meta.get("roi")
                region = crop_norm(screen, roi) if roi else screen
                if match_template(region, tmpls[tname], threshold=threshold):
                    self._emit(f"{self.mode}: learned [{bucket}] '{key}' -> acting")
                    if meta.get("action") == "tap" and "x" in meta and "y" in meta:
                        self.ctrl.tap_norm(float(meta["x"]), float(meta["y"]))
                    else:
                        self.ctrl.press("go_back")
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
        if self.ctrl.reload_learned_if_changed():
            clear_template_cache()

        h, w = screen.shape[:2]
        entries = self.ctrl.learned_screens[bucket]
        if entries:
            existing_tmpls = load_templates([f"learned/{bucket}/{ek}" for ek in entries], screen_size=(w, h))
            for ek, meta in entries.items():
                tname = f"learned/{bucket}/{ek}"
                if tname not in existing_tmpls or meta.get("action") != action:
                    continue
                roi = meta.get("roi")
                region = crop_norm(screen, roi) if roi else screen
                if match_template(region, existing_tmpls[tname], threshold=0.88):
                    if action != "tap" or (
                        "x" in meta
                        and "y" in meta
                        and abs(float(meta["x"]) - float(decision["x"])) <= 0.04
                        and abs(float(meta["y"]) - float(decision["y"])) <= 0.04
                    ):
                        return

        n = 1
        while (
            f"{bucket}-{n}" in entries
            or os.path.isfile(os.path.join(LEARNED_DIR, bucket, f"{bucket}-{n}.png"))
        ):
            n += 1
        key = f"{bucket}-{n}"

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
        cv2.imwrite(os.path.join(LEARNED_DIR, bucket, f"{key}_full.png"), screen)

        if (w, h) != (1920, 1080):
            nw = max(1, int(round(btn.shape[1] * 1920.0 / w)))
            nh = max(1, int(round(btn.shape[0] * 1080.0 / h)))
            btn = cv2.resize(btn, (nw, nh), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(LEARNED_DIR, bucket, f"{key}.png"), btn)

        pad = 0.04 if bucket == "ad" else 0.06
        padded_roi = [
            max(0.0, round(x1 - pad, 4)),
            max(0.0, round(y1 - pad, 4)),
            min(1.0, round(x2 + pad, 4)),
            min(1.0, round(y2 + pad, 4)),
        ]
        entry = {
            "template": f"{bucket}/{key}.png",
            "roi": padded_roi,
            "action": action,
        }
        if action == "tap":
            entry["x"] = round(float(decision["x"]), 4)
            entry["y"] = round(float(decision["y"]), 4)
        self.ctrl.learned_screens[bucket][key] = entry
        self.ctrl.save_learned_bucket(bucket)
        clear_template_cache()
        self._emit(f"Learned [{bucket}] '{key}' ({action}) -> saved to learned/{bucket}.json")

    def _handle_openrouter_rate_limit(self, retry_after=60.0):
        extra = float(self._cfg("openrouter", "rate_limit_extra_backoff_sec", 60.0))
        min_wait = float(self._cfg("openrouter", "rate_limit_min_backoff_sec", 180.0))
        wait_sec = max(int(min_wait), int(retry_after) + int(extra))
        self._emit(
            f"{self.mode}: OpenRouter HTTP 429 rate-limited (~{retry_after:.0f}s) -> recovering"
        )
        self.ad_llm_calls = 0
        self._ad_cap_stage = 0
        if self.mode == "AD_MODE":
            self.state.set_ad_cooldown_seconds(wait_sec)
            self._emit(
                f"AD: pausing ads for {format_duration(wait_sec)} due to OpenRouter 429 -> switching task"
            )
            next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
            self.set_mode(next_mode)
            return
        if self.mode == "CHECK_TIMERS_MODE":
            self.set_mode("MAIN_MODE")
            return
        self._sleep_jittered(min(30.0, retry_after), "waiting out OpenRouter rate limit")

    def _handle_vision_action(self, decision, screen=None):
        action = decision.get("action")
        stype = decision.get("screen_type", "unknown")
        if action == "rate_limited":
            self._handle_openrouter_rate_limit(float(decision.get("retry_after", 60.0)))
            return "rate_limited"
        if action == "back":
            self._emit(f"OpenRouter ({stype}) -> back")
            self.ctrl.press("go_back")
        elif action == "tap":
            x, y = float(decision["x"]), float(decision["y"])
            self._emit(f"OpenRouter ({stype}) -> tap ({x:.2f}, {y:.2f})")
            self.ctrl.tap_norm(x, y)
        else:
            self._emit(f"OpenRouter ({stype}) -> wait")
            return action

        if screen is not None and action in ("tap", "back"):
            self.wake_event.wait(2.0)
            if not self.stopped and not self.wake_event.is_set():
                after = decode_png(self.ctrl.screencap())
                if screens_differ(screen, after, threshold=4.0):
                    self._learn_from_vision(screen, decision)
                else:
                    self._emit("OpenRouter action had no effect -> skipped learning")
        return action

    def _ask_vision(self, screen, reason):
        self.state.bump_stat("llm_calls")
        self._emit(f"{self.mode}: {reason} -> asking OpenRouter")
        try:
            return self._handle_vision_action(ask_openrouter(screen), screen=screen)
        except Exception as exc:
            self._emit(f"{self.mode}: OpenRouter error: {exc}")
            return None

    def _wait_for_home_after_restart(self, timeout=None):
        if timeout is None:
            timeout = float(self._cfg("restart", "home_timeout_sec", 120.0))
        launch_wait = float(self._cfg("restart", "launch_wait_sec", 5.0))
        home_interval = float(self._cfg("restart", "home_check_interval_sec", 2.0))
        home_idle = int(self._cfg("restart", "home_max_idle_checks", 8))
        self._restart_failed = False
        self._sleep_jittered(launch_wait, "launching MK Mobile")
        reached = self._wait_for_expected_screen(
            "screens/home",
            interval=home_interval,
            max_idle_checks=home_idle,
            max_total=timeout,
            threshold=0.85,
            ask_ai_on_stall=True,
            ensure_foreground=True,
            label="home",
        )
        if reached:
            self._restart_failed = False
            self.state.set_screen("home", "restart_complete")
            self._emit("Restart complete -> Home screen detected")
            return True
        self._restart_failed = True
        self._emit("Restart: did not reach Home screen")
        return False

    def _read_and_save_ad_cooldown(self, screen):
        self._emit("AD: reading cooldown timer via OpenRouter")
        self.state.bump_stat("llm_calls")
        wait_sec = ask_ad_cooldown_seconds(screen)
        self.state.set_ad_cooldown_seconds(wait_sec)
        self._emit(f"AD: cooldown ~{format_duration(wait_sec)} -> saved to state.json")

    def _handle_daily_login_bonus(self, screen):
        h, w = screen.shape[:2]
        tmpls = load_templates(["daily/test_your_luck"], screen_size=(w, h))
        if not match_roi(screen, tmpls, "daily/test_your_luck", threshold=0.70):
            self._daily_login_handled = False
            return False

        card_index = random.randrange(len(DAILY_LOGIN_CARD_CENTERS))
        x, y = DAILY_LOGIN_CARD_CENTERS[card_index]
        self._emit(
            f"{self.mode}: daily login bonus detected -> selecting card "
            f"{card_index + 1}/{len(DAILY_LOGIN_CARD_CENTERS)}"
        )
        self.ctrl.tap_norm(x, y, min_delay=0.3)
        self.state.set_screen("daily_login_bonus", f"choose_card_{card_index + 1}")
        self._daily_login_handled = True
        self._sleep_jittered(2.5, "revealing daily login bonus")
        return True

    def _apply_claim_rules(self, screen, tmpls, rules):
        for rule in rules:
            matched, pos = match_roi_center(
                screen, tmpls, rule["template"], threshold=rule.get("threshold", 0.80)
            )
            if not matched:
                continue
            self.state.set_screen(rule["screen"], rule["action"])
            if rule.get("bump_stat"):
                self.state.bump_stat(rule["bump_stat"])
            self._emit(f"{self.mode}: {rule['label']} -> tapping")
            self.ctrl.tap_norm(pos[0], pos[1])
            self._sleep_jittered(rule.get("sleep", 2.0), rule.get("wait_reason", rule["action"]))
            return True
        return False

    def _guard_screen(
        self, screen, focus="", loading_timeout=20.0, restart_on_stuck=True
    ):
        game_active = "GameActivity" in focus
        if "com.android.vending" in focus or "com.android.chrome" in focus:
            self.state.set_screen("external_app", "go_back")
            self.state.bump_stat("errors_handled")
            self._emit(f"{self.mode}: external app detected -> back")
            self.ctrl.press("go_back")
            self._sleep_jittered(2.0, "closing external app")
            return True
        if "launcher" in focus.lower():
            self.state.set_screen("launcher_crash", "ensure_foreground")
            self.state.bump_stat("errors_handled")
            self._emit(f"{self.mode}: game exited to launcher -> bringing to foreground")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(3.0, "returning to game")
            return True
        if game_active and self._handle_daily_login_bonus(screen):
            return True
        h, w = screen.shape[:2]
        rules_cfg = getattr(self.ctrl, "claiming_rules", None) or {}
        before_rules = rules_cfg.get("before_darkened", [])
        after_rules = rules_cfg.get("after_darkened", [])
        rule_tmpls = [r["template"] for r in before_rules + after_rules]
        guard_tmpls = load_templates(rule_tmpls, screen_size=(w, h)) if rule_tmpls else {}
        if self._apply_claim_rules(screen, guard_tmpls, before_rules):
            return True
        if game_active and is_darkened_overlay(screen) and self._check_learned(screen, buckets=("error",)):
            return True
        if self._apply_claim_rules(screen, guard_tmpls, after_rules):
            return True
        return False

    def _wait_for_expected_screen(
        self,
        expected,
        interval=None,
        max_idle_checks=None,
        max_total=None,
        threshold=0.80,
        ask_ai_on_stall=False,
        ensure_foreground=False,
        retry_action=None,
        source_screen=None,
        label="next screen",
    ):
        if interval is None:
            interval = float(self._cfg("navigation", "check_interval_sec", 1.5))
        if max_idle_checks is None:
            max_idle_checks = int(self._cfg("navigation", "max_idle_checks", 8))
        if max_total is None:
            max_total = float(self._cfg("navigation", "max_total_wait_sec", 45.0))
        action_retries = int(self._cfg("navigation", "action_retries", 2))
        names = (expected,) if isinstance(expected, str) else tuple(expected)
        gen = getattr(self, "_cancel_gen", 0)
        hard_end = time.monotonic() + max_total
        prev_frame = None
        idle_checks = 0
        ai_attempts = 0
        retries_used = 0
        guard_cleared = False
        try:
            while not self._cancelled(gen) and time.monotonic() < hard_end:
                focus = self.ctrl.get_current_focus()
                if ensure_foreground and self.ctrl.game_package not in focus:
                    self.ctrl.ensure_game_foreground()
                    self._sleep_jittered(2.5, "waiting for game")
                    continue
                screen = decode_png(self.ctrl.screencap())
                h, w = screen.shape[:2]
                tmpls = load_templates(names, screen_size=(w, h))
                if any(match_roi(screen, tmpls, n, threshold=threshold) for n in names):
                    return True
                if self._guard_screen(screen, focus=focus):
                    prev_frame = None
                    idle_checks = 0
                    guard_cleared = True
                    continue
                if self._check_learned(screen, buckets=("error", "game")):
                    prev_frame = None
                    idle_checks = 0
                    continue
                known = self.detect_screen(screen)
                if known is not None and source_screen is not None and known != source_screen:
                    self._emit(
                        f"{self.mode}: redirected to '{known}' while waiting for '{label}'"
                    )
                    return False
                if prev_frame is not None and screens_differ(prev_frame, screen, threshold=3.0):
                    idle_checks = 0
                elif prev_frame is not None:
                    idle_checks += 1
                prev_frame = screen
                if (
                    retry_action is not None
                    and retries_used < action_retries
                    and (guard_cleared or idle_checks == 3)
                    and (source_screen is None or known == source_screen)
                ):
                    retries_used += 1
                    guard_cleared = False
                    idle_checks = 0
                    prev_frame = None
                    self._emit(
                        f"{self.mode}: still on '{source_screen or label}' -> retrying tap ({retries_used}/2)"
                    )
                    retry_action()
                    continue
                if idle_checks >= max_idle_checks:
                    if ask_ai_on_stall and ai_attempts < 2:
                        ai_attempts += 1
                        idle_checks = 0
                        prev_frame = None
                        res = self._ask_vision(screen, f"stalled waiting for {label}")
                        if res == "rate_limited":
                            return False
                        continue
                    self._emit(
                        f"{self.mode}: '{label}' stalled ({idle_checks} static checks)"
                    )
                    return False
                remaining = max(0.0, hard_end - time.monotonic())
                self.wait_label = f"waiting for {label}"
                self.wait_remaining = remaining
                self.wake_event.wait(min(interval, remaining))
        finally:
            self.wait_label = ""
            self.wait_remaining = 0.0
        return False

    def _safe_action(
        self,
        action_fn,
        label,
        verify=True,
        expect=None,
        expect_timeout=20.0,
        expect_threshold=0.80,
    ):
        gen = getattr(self, "_cancel_gen", 0)
        focus = self.ctrl.get_current_focus()
        check = decode_png(self.ctrl.screencap())
        if self._guard_screen(check, focus=focus):
            self._emit(f"{self.mode}: action '{label}' deferred while handling screen")
            return False
        source_screen = self.detect_screen(check) if expect is not None else None
        action_fn()
        if verify and not self._cancelled(gen):
            after_focus = self.ctrl.get_current_focus()
            after = decode_png(self.ctrl.screencap())
            if (
                not screens_differ(check, after, threshold=3.0)
                and not self._guard_screen(after, focus=after_focus)
            ):
                self._emit(f"{self.mode}: '{label}' had no visual change -> retrying once")
                action_fn()
        if expect is not None and not self._cancelled(gen):
            expect_label = expect if isinstance(expect, str) else ", ".join(expect)
            cfg_interval = float(self._cfg("navigation", "check_interval_sec", 1.5))
            cfg_total = float(self._cfg("navigation", "max_total_wait_sec", 45.0))
            self._wait_for_expected_screen(
                expect,
                max_idle_checks=max(4, int(expect_timeout / max(0.5, cfg_interval))),
                max_total=max(cfg_total, expect_timeout * 2.0),
                threshold=expect_threshold,
                retry_action=action_fn if verify else None,
                source_screen=source_screen,
                label=expect_label,
            )
        return True

    def safe_press(
        self,
        name,
        min_delay=1.0,
        verify=True,
        expect=None,
        expect_timeout=20.0,
        expect_threshold=0.80,
    ):
        return self._safe_action(
            lambda: self.ctrl.press(name, min_delay=min_delay),
            name,
            verify=verify,
            expect=expect,
            expect_timeout=expect_timeout,
            expect_threshold=expect_threshold,
        )

    def safe_tap_norm(
        self,
        x,
        y,
        label="tap",
        min_delay=1.0,
        verify=True,
        expect=None,
        expect_timeout=20.0,
        expect_threshold=0.80,
    ):
        return self._safe_action(
            lambda: self.ctrl.tap_norm(x, y, min_delay=min_delay),
            label,
            verify=verify,
            expect=expect,
            expect_timeout=expect_timeout,
            expect_threshold=expect_threshold,
        )

    def safe_swipe_norm(self, x1, y1, x2, y2, duration_ms, label="swipe"):
        return self._safe_action(
            lambda: self.ctrl.swipe_norm(x1, y1, x2, y2, duration_ms),
            label,
            verify=False,
        )

    def _wait_with_screen_checks(self, observation, duration, reason, tmpls=None, expected_screen=None):
        gen = getattr(self, "_cancel_gen", 0)
        self.wake_event.clear()
        self.wait_label = reason
        end = time.monotonic() + duration
        while not self._cancelled(gen) and not self.wake_event.is_set():
            remaining = max(0.0, end - time.monotonic())
            self.wait_remaining = remaining
            if remaining <= 0:
                break
            self.wake_event.wait(min(1.0, remaining))
            if self._cancelled(gen) or self.wake_event.is_set():
                break
            focus = self.ctrl.get_current_focus()
            screen = decode_png(self.ctrl.screencap())
            observation.frame = screen
            observation.focus = focus
            if self._guard_screen(screen, focus=focus):
                return True
            if expected_screen is not None and not match_roi(
                screen, tmpls, expected_screen, threshold=0.85
            ):
                return True
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.wake_event.clear()
        return False

    def _try_back_to_home(self, loop, observation, max_presses=None):
        if max_presses is None:
            max_presses = int(self._cfg("navigation", "back_max_presses", 5))
        frame = observation.frame
        unchanged = (
            loop.last_recovery_frame is not None
            and not screens_differ(loop.last_recovery_frame, frame, threshold=4.0)
        )
        if unchanged and loop.last_recovery_action == "llm":
            self._emit(f"{self.mode}: unknown screen unchanged after recovery -> waiting")
            self._sleep_jittered(2.0, "waiting for unknown screen")
            return True
        if (unchanged and loop.last_recovery_action == "back") or loop.back_attempts >= max_presses:
            loop.last_recovery_frame = frame.copy()
            loop.last_recovery_action = "llm"
            self._ask_vision(frame, "unknown screen stuck after Back")
            self._sleep_jittered(2.5, "checking screen after OpenRouter")
            return True

        loop.last_recovery_frame = frame.copy()
        loop.last_recovery_action = "back"
        loop.back_attempts += 1
        self._emit(
            f"{self.mode}: unknown screen -> back ({loop.back_attempts}/{max_presses}); "
            "will inspect the next screen before continuing"
        )
        self.ctrl.press("back_button")
        self._sleep_jittered(2.5, "checking screen after Back")
        return True

    def _claim_rewards_loop(self, max_steps=None):
        if max_steps is None:
            max_steps = int(self._cfg("navigation", "claim_loop_max_steps", 12))
        gen = getattr(self, "_cancel_gen", 0)
        prev_frame = None
        static_no_hit = 0
        for _ in range(max_steps):
            if self._cancelled(gen) or self.wake_event.is_set():
                return
            self.wake_event.wait(1.0)
            if self._cancelled(gen) or self.wake_event.is_set():
                return
            focus = self.ctrl.get_current_focus()
            cur = decode_png(self.ctrl.screencap())
            if self._guard_screen(cur, focus=focus):
                prev_frame = None
                static_no_hit = 0
                continue
            if self._check_learned(cur, buckets=("error", "game")):
                prev_frame = None
                static_no_hit = 0
                continue
            if prev_frame is not None and screens_differ(prev_frame, cur, threshold=3.0):
                static_no_hit = 0
            elif prev_frame is not None:
                static_no_hit += 1
                if static_no_hit >= 2:
                    break
            prev_frame = cur

    def _restart_after_ad_stall(self, reason):
        self.ad_llm_calls = 0
        self._ad_cap_stage = 0
        self.wait_remaining = 0.0
        self.wait_label = ""
        self.state.bump_stat("errors_handled")
        self.state.set_screen("ad_stuck_loading", "restart_game")
        self._emit(f"AD: {reason} -> restarting game")
        self.ctrl.restart_game()
        self._wait_for_home_after_restart()
        return False

    def _ad_returned_to_game(self, screen, tmpls, return_to_game):
        if return_to_game:
            return (
                match_roi(screen, tmpls, "battle/battle_fight_btn_final", threshold=0.80)
                or match_roi(screen, tmpls, "qb/quick_battle_fight", threshold=0.80)
                or match_roi(screen, tmpls, "screens/battle_map", threshold=0.85)
                or match_roi(screen, tmpls, "screens/home", threshold=0.85)
            )
        return match_roi(screen, tmpls, "screens/ad_watch_screen", threshold=0.85)

    def _watch_single_ad(self, trigger_ctrl, pre_screen, tmpls, return_to_game=False):
        if not self.safe_press(trigger_ctrl):
            return False

        gen = getattr(self, "_cancel_gen", 0)
        self.wake_event.clear()
        self.ad_llm_calls = 0
        self._ad_cap_stage = 0
        start_timeout = float(self._cfg("ads", "start_timeout_sec", 30.0))
        poll_interval = float(self._cfg("ads", "poll_interval_sec", 2.0))
        tap_cooldown = float(self._cfg("ads", "tap_cooldown_sec", 5.0))
        learned_after = int(self._cfg("ads", "learned_check_after_polls", 3))
        static_cap = int(self._cfg("ads", "static_checks_before_ai", 3))
        moving_first_cap = int(self._cfg("ads", "moving_checks_before_first_ai", 18))
        moving_next_cap = int(self._cfg("ads", "moving_checks_before_next_ai", 6))
        max_ai_calls = int(self._cfg("ads", "max_ai_calls_per_ad", 12))
        start_deadline = time.monotonic() + start_timeout
        last_tap_ts = time.monotonic()
        self.wait_label = "waiting for ad to start"
        started = False

        while not self._cancelled(gen) and not self.wake_event.is_set():
            focus = self.ctrl.get_current_focus()
            screen = decode_png(self.ctrl.screencap())
            if self._guard_screen(screen, focus=focus):
                last_tap_ts = 0.0
                continue

            if return_to_game:
                trigger_still_visible = (
                    match_roi(screen, tmpls, "battle/recharge_team_final", threshold=0.80)
                    or match_roi(screen, tmpls, "battle/tower_refresh_ad_final", threshold=0.80)
                )
            else:
                trigger_still_visible = match_roi(screen, tmpls, "ad_watch_btn_final", threshold=0.85)
            if trigger_still_visible:
                if time.monotonic() - last_tap_ts >= tap_cooldown:
                    self._emit(f"AD: '{trigger_ctrl}' still visible -> re-tapping")
                    self.ctrl.press(trigger_ctrl)
                    last_tap_ts = time.monotonic()
            elif screens_differ(pre_screen, screen, threshold=4.0):
                known = self.detect_screen(screen)
                if known is not None:
                    self.wait_remaining = 0.0
                    self.wait_label = ""
                    self._emit(f"AD: landed on '{known}' instead of ad -> cancelling ad wait")
                    return False
                started = True
                break

            remaining = start_deadline - time.monotonic()
            self.wait_remaining = max(0.0, remaining)
            if remaining <= 0:
                return self._restart_after_ad_stall(f"remained on ad button screen for over {int(start_timeout)}s")
            self.wake_event.wait(min(0.5, remaining))

        self.wait_remaining = 0.0
        self.wait_label = ""
        if not started or self._cancelled(gen):
            return False

        self.state.set_screen("ad_playing", "watching_ad")
        self._emit("AD: ad started -> checking learned ads & screen changes")
        checks = 0
        static_checks = 0
        moving_checks = 0
        prev_frame = None
        cap_stage = 0

        while not self._cancelled(gen) and not self.wake_event.is_set():
            focus = self.ctrl.get_current_focus()
            screen = decode_png(self.ctrl.screencap())
            if self._guard_screen(screen, focus=focus):
                prev_frame = None
                static_checks = 0
                continue

            if self._ad_returned_to_game(screen, tmpls, return_to_game):
                self.wait_remaining = 0.0
                self.wait_label = ""
                self.state.set_screen("ad_complete", "ad_returned_to_game")
                self.state.bump_stat("ads_watched")
                self.ad_llm_calls = 0
                self._ad_cap_stage = 0
                self._emit("AD: returned to in-game ad screen -> complete")
                return True

            checks += 1
            if checks >= learned_after and self._check_learned(screen, buckets=("ad", "error", "game")):
                prev_frame = None
                static_checks = 0
                moving_checks = 0
                continue

            if prev_frame is not None and screens_differ(prev_frame, screen, threshold=3.0):
                static_checks = 0
                moving_checks += 1
            elif prev_frame is not None:
                static_checks += 1
            prev_frame = screen

            moving_cap = moving_first_cap if self.ad_llm_calls == 0 else moving_next_cap
            if static_checks >= static_cap or moving_checks >= moving_cap:
                static_checks = 0
                moving_checks = 0
                prev_frame = None
                if self.ad_llm_calls >= max_ai_calls:
                    if cap_stage == 0:
                        cap_stage = 1
                        self._emit(f"AD: {max_ai_calls} OpenRouter checks without return -> pressing Back once")
                        self.ctrl.press("go_back")
                    elif cap_stage == 1:
                        cap_stage = 2
                        self._emit("AD: still in ad -> tapping top-right X")
                        self.ctrl.tap_norm(0.975, 0.048, min_delay=0.5)
                    else:
                        self.ad_llm_calls = 0
                        self.wait_remaining = 0.0
                        self.wait_label = ""
                        self._emit("AD: ad did not return after close attempts -> stopping ad watch")
                        return False
                else:
                    self.ad_llm_calls += 1
                    if self._ask_vision(screen, f"ad check ({self.ad_llm_calls}/{max_ai_calls})") == "rate_limited":
                        return False

            self.wait_label = "watching ad"
            self.wait_remaining = 0.0
            self.wake_event.wait(poll_interval)

        self.wait_remaining = 0.0
        self.wait_label = ""
        return False

    def detect_screen(self, screen):
        game_map = getattr(self.ctrl, "game_map", None) or {}
        screens = game_map.get("screens", {})
        if not screens:
            return None
        names = []
        for spec in screens.values():
            for key in ("template", "requires"):
                t = spec.get(key)
                if t and t not in names:
                    names.append(t)
        h, w = screen.shape[:2]
        tmpls = load_templates(names, screen_size=(w, h))
        for name, spec in screens.items():
            req = spec.get("requires")
            if req and not match_roi(screen, tmpls, req, threshold=0.80):
                continue
            if match_roi(screen, tmpls, spec["template"], threshold=spec.get("threshold", 0.80)):
                return name
        return None

    def _find_nav_path(self, start, target):
        if start == target:
            return []
        transitions = (getattr(self.ctrl, "game_map", None) or {}).get("transitions", {})
        queue = [(start, [])]
        visited = {start}
        while queue:
            node, path = queue.pop(0)
            for nxt in transitions.get(node, {}):
                if nxt in visited:
                    continue
                new_path = path + [nxt]
                if nxt == target:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return None

    def navigate(self, target, screen):
        current = self.detect_screen(screen)
        if current == target:
            return "arrived"
        if current is None:
            return "unknown"
        path = self._find_nav_path(current, target)
        if not path:
            return "unknown"
        next_node = path[0]
        game_map = self.ctrl.game_map
        edge = game_map["transitions"][current][next_node]
        if edge.get("special") == "free_rewards_banner":
            h, w = screen.shape[:2]
            tmpls = load_templates(["home_free_rewards"], screen_size=(w, h))
            self._tap_free_rewards_banner(screen, tmpls, prefix="NAV")
            return "moved"
        next_spec = game_map["screens"][next_node]
        ctrl_name = edge["control"]
        self.state.set_screen(current, f"nav_to_{next_node}")
        self._emit(f"NAV: {current} -> {next_node} ({ctrl_name})")
        self.safe_press(
            ctrl_name,
            expect=next_spec["template"],
            expect_threshold=next_spec.get("threshold", 0.80),
        )
        return "moved"

    def _tap_free_rewards_banner(self, screen, tmpls, prefix="AD"):
        if match_roi(screen, tmpls, "home_free_rewards", threshold=0.75):
            self.state.set_screen("home", "open_free_rewards")
            self._emit(f"{prefix}: FREE REWARDS banner -> fast tap")
            return self.safe_press(
                "home_free_rewards", min_delay=0.3, expect="screens/free_rewards_store"
            )
        self._emit(f"{prefix}: spam-scanning carousel for FREE REWARDS banner")
        gen = getattr(self, "_cancel_gen", 0)
        end = time.monotonic() + 20.0
        while not self._cancelled(gen) and not self.wake_event.is_set() and time.monotonic() < end:
            focus = self.ctrl.get_current_focus()
            cur = decode_png(self.ctrl.screencap())
            if self._guard_screen(cur, focus=focus):
                return True
            if match_roi(cur, tmpls, "home_free_rewards", threshold=0.75):
                self.state.set_screen("home", "open_free_rewards")
                self._emit(f"{prefix}: FREE REWARDS banner appeared -> fast tap")
                return self.safe_press(
                    "home_free_rewards", min_delay=0.3, expect="screens/free_rewards_store"
                )
        return False

    def step_quest(self, observation):
        self._emit("QUEST: capturing screen")
        screen = observation.frame
        tmpls = load_templates(
            [
                "screens/quest_map",
                "quest_claim_final",
                "quest_repeat_final",
            ],
            screen_size=(screen.shape[1], screen.shape[0]),
        )

        if match_roi(screen, tmpls, "quest_repeat_final", threshold=0.80):
            self.state.set_screen("quest_repeat", "repeat_quest")
            self._emit("QUEST: reward screen -> repeating quest")
            if self.safe_press("quest_repeat"):
                self.state.bump_stat("quests_claimed")
                self._sleep_jittered(1.5, "waiting for transition")
                self._sleep_jittered(1.5, "repeating quest")
            return

        if match_roi(screen, tmpls, "quest_claim_final", threshold=0.90):
            self.state.set_screen("quest_claim", "claim_rewards")
            self._emit("QUEST: claiming rewards")
            if not self.safe_press("quest_claim"):
                return
            self._sleep_jittered(1.5, "waiting for transition")
            gen = getattr(self, "_cancel_gen", 0)
            for _ in range(10):
                if self._cancelled(gen) or self.wake_event.is_set():
                    return
                self.wake_event.wait(1.0)
                if self.wake_event.is_set():
                    return
                repeat_screen = decode_png(self.ctrl.screencap())
                repeat_focus = self.ctrl.get_current_focus()
                if self._guard_screen(repeat_screen, focus=repeat_focus):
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

        if match_roi(screen, tmpls, "screens/quest_map", threshold=0.85):
            ready_tap = None
            ready_towers = []
            ongoing_towers = []
            for marker_x, marker_y in find_tower_markers(screen):
                tower_top = (marker_x - 0.05, marker_y - 0.16, marker_x, marker_y - 0.04)
                tap_x, tap_y = marker_x - 0.025, marker_y + 0.025
                tower_number = tower_number_at(tap_x, tap_y)
                tower_label = f"T{tower_number}" if tower_number is not None else "?"
                if has_green_hue(screen, tower_top):
                    ongoing_towers.append(tower_label)
                    continue
                ready_towers.append(tower_label)
                if ready_tap is None:
                    ready_tap = (tap_x, tap_y)

            ready_towers = list(dict.fromkeys(ready_towers))[:3]
            ongoing_towers = list(dict.fromkeys(ongoing_towers))[:3]
            self.tower_summary = (
                f"Ready: {', '.join(ready_towers) or 'None'}   "
                f"Ongoing: {', '.join(ongoing_towers) or 'None'}"
            )
            tower_report = (tuple(ready_towers), tuple(ongoing_towers))
            if tower_report != self._last_tower_report:
                self._last_tower_report = tower_report
                self._emit(f"QUEST: tower status -> {self.tower_summary}")

            if ready_tap is not None:
                tap_x, tap_y = ready_tap
                self.state.set_screen("quest_map", "open_detected_tower")
                self._emit("QUEST: ready tower marker detected -> opening")
                if self.safe_tap_norm(tap_x, tap_y, label="detected ready tower"):
                    self._sleep_jittered(2.0, "opening detected tower")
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

            quest_min = float(self._cfg("loops", "quest_wait_min_sec", 30.0))
            quest_max = float(self._cfg("loops", "quest_wait_max_sec", 60.0))
            self._emit("QUEST: quests ongoing")
            self._wait_with_screen_checks(
                observation,
                random.uniform(quest_min, max(quest_min, quest_max)),
                "quests ongoing",
                tmpls=tmpls,
                expected_screen="screens/quest_map",
            )
            return

        if self.navigate("quest_map", screen) == "moved":
            return

        if self._check_learned(screen):
            return

        self.state.set_screen("unknown", "waiting_unknown")
        self._emit(f"QUEST: unknown screen -> shared recovery ({screen.shape[1]}x{screen.shape[0]})")
        self._sleep_jittered(2.5, "waiting for unknown screen")

    def step_ad(self, observation):
        self._emit("AD: capturing screen")
        screen = observation.frame
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "errors/retry_connection_final",
                "screens/free_rewards_store",
                "ad_earn_free",
                "screens/ad_watch_screen",
                "ad_mystery_pack",
                "ad_watch_btn_final",
                "add_to_kollection_final",
                "skip_all_final",
                "fuse_final",
            ],
            screen_size=(w, h),
        )

        if match_roi(screen, tmpls, "screens/ad_watch_screen", threshold=0.85) and is_mystery_pack_greyed_out(screen):
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self.ad_no_btn_count = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
            self.state.set_screen("watch_ad_cooldown", "mystery_pack_greyed")
            self._read_and_save_ad_cooldown(screen)
            self._emit("AD: step 10 greyed out (ads done) -> home")
            if self.safe_press("home_button", expect="screens/home"):
                next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
                self.set_mode(next_mode)
                self._sleep_jittered(2.5, f"returning to {next_mode}")
            return

        if match_roi(screen, tmpls, "ad_watch_btn_final", threshold=0.85):
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self.ad_no_btn_count = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
            self.state.set_screen("watch_ad", "tap_watch_ad")
            self._emit("AD: WATCH AD found -> tapping")
            if self._watch_single_ad("ad_watch_btn", screen, tmpls, return_to_game=False):
                self._claim_rewards_loop(6)
            return

        if match_roi(screen, tmpls, "screens/ad_watch_screen", threshold=0.85) or match_roi(
            screen, tmpls, "ad_mystery_pack", threshold=0.85
        ):
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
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
            if self.safe_press("home_button", expect="screens/home"):
                next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
                self.set_mode(next_mode)
                self._sleep_jittered(2.5, f"returning to {next_mode}")
            return

        if match_roi(screen, tmpls, "screens/free_rewards_store", threshold=0.85):
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self.ad_no_btn_count = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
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
            if self.safe_swipe_norm(0.85, 0.55, 0.25, 0.55, 400, label="scrolling Free Rewards"):
                self._sleep_jittered(1.5, "scrolling Free Rewards")
            return

        if self.navigate("free_rewards_store", screen) == "moved":
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self.ad_no_btn_count = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
            return

        if self._check_learned(screen):
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self._ad_prev_unknown_frame = None
            self._ad_unknown_static = 0
            return

        if self._ad_prev_unknown_frame is not None and not screens_differ(
            self._ad_prev_unknown_frame, screen, threshold=3.0
        ):
            self._ad_unknown_static += 1
        else:
            self._ad_unknown_static = 0
        self._ad_prev_unknown_frame = screen
        unknown_static_limit = int(self._cfg("ads", "unknown_static_before_ai", 3))
        max_ai_calls = int(self._cfg("ads", "max_ai_calls_per_ad", 12))
        exhaust_cooldown = int(self._cfg("ads", "cooldown_on_exhaustion_sec", 180))
        idle_poll = float(self._cfg("ads", "idle_poll_wait_sec", 12.0))
        if self._ad_unknown_static < unknown_static_limit:
            self._sleep_jittered(1.5, "waiting for screen to settle")
            return
        self._ad_unknown_static = 0
        self._ad_prev_unknown_frame = None

        if self.ad_llm_calls >= max_ai_calls:
            if self._ad_cap_stage == 0:
                self._ad_cap_stage = 1
                self.state.set_screen("ad_stuck", "go_back_cap")
                self._emit(f"AD: max LLM calls ({max_ai_calls}) -> pressing Back once")
                self.ctrl.press("go_back")
                self._sleep_jittered(2.5, "checking ad after Back")
                return
            if self._ad_cap_stage == 1:
                self._ad_cap_stage = 2
                self.state.set_screen("ad_stuck", "tap_top_right_close")
                self._emit("AD: still stuck after Back -> tapping top-right X")
                self.ctrl.tap_norm(0.975, 0.048, min_delay=0.5)
                self._sleep_jittered(2.5, "checking ad after top-right X")
                return
            self.ad_llm_calls = 0
            self._ad_cap_stage = 0
            self.state.set_ad_cooldown_seconds(exhaust_cooldown)
            self._emit(f"AD: still stuck after {max_ai_calls} OpenRouter checks -> pausing ads {exhaust_cooldown}s & switching task")
            next_mode = "MAIN_MODE" if self._return_to_main else "QUEST_MODE"
            self.set_mode(next_mode)
            return

        self.ad_llm_calls += 1
        self.state.set_screen("ad_or_unknown", "ask_openrouter")
        self._ask_vision(screen, f"ad check ({self.ad_llm_calls}/{max_ai_calls})")
        self._sleep_jittered(idle_poll, "ad poll")

    def _step_autobattle_fight(self, screen, tmpls, prefix="FIGHT", on_win=None, can_fight=True, soul_fallback=False):
        if match_roi(screen, tmpls, "battle/battle_win_continue_final", threshold=0.80):
            if is_defeat_banner(screen):
                self.state.set_screen("battle_defeat", "defeat_stop")
                self._emit(f"{prefix}: DEFEAT detected -> stopping & alerting!")
                self._play_alert()
                self.set_mode("IDLE")
                return "defeat"
            self.state.set_screen("battle_win", "tap_continue_x2")
            self._emit(f"{prefix}: YOU WIN -> tapping Continue (x2)")
            if self.safe_press("battle_win_continue", verify=False):
                self.safe_press("battle_win_continue", verify=False)
                self._sleep_jittered(1.5, "waiting for transition")
                self._claim_rewards_loop(4)
                if on_win is not None:
                    on_win()
                self._sleep_jittered(1.5, "advancing battle")
            return "win"

        if match_roi(screen, tmpls, "battle/battle_not_auto", threshold=0.80):
            self.state.set_screen("battle_fight", "enable_auto_x2")
            self._emit(f"{prefix}: AUTO off -> tapping twice (0.5s) for >>")
            if self.safe_press("battle_auto_btn", min_delay=0.5, verify=False):
                self.safe_press("battle_auto_btn", verify=False)
                self._sleep_jittered(2.0, "starting >> auto battle")
            return "auto_on"

        if match_roi(screen, tmpls, "battle/battle_on_auto", threshold=0.80):
            self.state.set_screen("battle_fight", "auto_battling")
            self._emit(f"{prefix}: >> auto active -> waiting")
            self._sleep_jittered(3.0, "auto-battling")
            return "auto_wait"

        has_ad_recharge = match_roi(
            screen, tmpls, "battle/recharge_team_final", threshold=0.80
        ) and not is_region_greyed_out(screen, SCREEN_ROIS["battle/recharge_team_final"])
        has_soul_recharge = match_roi(
            screen, tmpls, "battle/recharge_souls_final", threshold=0.75
        )
        if has_ad_recharge or has_soul_recharge:
            if soul_fallback:
                if has_ad_recharge:
                    self.state.set_screen("battle_recharge", "tap_recharge_team")
                    self._emit(f"{prefix}: out of stamina -> RECHARGE TEAM (watching 1 ad)")
                    self._watch_single_ad("battle_recharge_team", screen, tmpls, return_to_game=True)
                    return "recharged"
                if has_soul_recharge:
                    self.state.set_screen("battle_recharge", "tap_recharge_souls")
                    self._emit(f"{prefix}: no ad recharge -> RECHARGE 3 Souls")
                    if self.safe_press("battle_recharge_souls"):
                        self._sleep_jittered(2.0, "recharging with 3 souls")
                    return "recharged"
            else:
                if self.state.spend_souls_recharge and has_soul_recharge:
                    self.state.set_screen("battle_recharge", "tap_recharge_souls")
                    self._emit(f"{prefix}: out of stamina -> RECHARGE 3 Souls")
                    if self.safe_press("battle_recharge_souls"):
                        self._sleep_jittered(2.0, "recharging with 3 souls")
                    return "recharged"
                if has_ad_recharge:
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
                    self._sleep_jittered(1.5, "waiting for transition")
                    self._sleep_jittered(1.5, "entering fight")
                return "fight"

        return None

    def step_battle(self, observation):
        self._emit("BATTLE: capturing screen")
        screen = observation.frame
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "errors/retry_connection_final",
                "add_to_kollection_final",
                "skip_all_final",
                "fuse_final",
                "screens/ad_watch_screen",
                "ad_mystery_pack",
                "screens/battle_map",
                "battle/battle_fight_btn_final",
                "battle/battle_presets_header",
                "battle/battle_not_auto",
                "battle/battle_on_auto",
                "battle/battle_win_continue_final",
                "battle/recharge_team_final",
                "battle/recharge_souls_final",
            ],
            screen_size=(w, h),
        )

        fight_res = self._step_autobattle_fight(
            screen, tmpls, prefix="BATTLE", can_fight=True
        )
        if fight_res is not None:
            if fight_res in ("win", "auto_on", "auto_wait", "recharged", "fight"):
                self.state.in_battle_tower = True
            return

        if match_roi(screen, tmpls, "battle/battle_presets_header", threshold=0.85):
            self.state.set_screen("battle_team", "close_preset_menu")
            self._emit("BATTLE: preset menu appeared -> closing; set up the team manually")
            if self.safe_press("go_back"):
                self._sleep_jittered(1.0, "returning to team")
            return

        if match_roi(screen, tmpls, "screens/battle_map", threshold=0.85):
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
                if self.safe_press("home_button", expect="screens/home"):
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

        if self.navigate("battle_map", screen) == "moved":
            return

        if self._check_learned(screen):
            return

        self.state.set_screen("battle_unknown", "wait")
        self._emit("BATTLE: unknown/transition screen -> waiting")
        self._sleep_jittered(2.0, "waiting for battle screen")

    def step_packs(self, observation):
        self._emit("PACKS: capturing screen")
        screen = observation.frame
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "screens/free_rewards_store",
                "screens/free_packs_tab",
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
                self._sleep_jittered(1.5, "waiting for transition")
                self._claim_rewards_loop(8)
                rem = max(0, self.state.daily_tasks["bronze_pack"]["remaining"] - 1)
                self.state.daily_tasks["bronze_pack"]["remaining"] = rem
                self.state.save()
                self._emit(f"PACKS: opened pack (left={rem})")
            return

        if match_roi(screen, tmpls, "screens/free_rewards_store", threshold=0.85) and match_roi(
            screen, tmpls, "screens/free_packs_tab", threshold=0.80
        ):
            if not is_region_greyed_out(screen, (0.26, 0.35, 0.56, 0.65)):
                self.state.set_screen("free_packs", "open_daily_pack")
                self._emit("PACKS: DAILY GIFT PACK ready -> tapping")
                if self.safe_press(
                    "daily_pack_free",
                    expect=("daily/pack_dice", "daily/pack_open_free_final"),
                ):
                    pass
                return
            if not is_region_greyed_out(screen, (0.62, 0.35, 0.92, 0.65)):
                self.state.set_screen("free_packs", "open_bronze_pack")
                self._emit("PACKS: BRONZE PACK ready -> tapping")
                if self.safe_press(
                    "bronze_pack_free",
                    expect=("daily/pack_dice", "daily/pack_open_free_final"),
                ):
                    pass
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
            if self.safe_press("home_button", expect="screens/home"):
                self._sleep_jittered(2.0, "returning Home")
            return

        if self.navigate("free_packs_tab", screen) == "moved":
            return

        if self._check_learned(screen):
            return

        self.state.set_screen("unknown", "waiting_unknown")
        self._sleep_jittered(2.0, "waiting for packs screen")

    def step_quick_battle(self, observation):
        focus = observation.focus
        if self.ctrl.game_package not in focus:
            self._emit("QB: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = observation.frame
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "screens/quick_battle_menu",
                "qb/quick_battle_fight",
                "battle/battle_fight_btn_final",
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

        if match_roi(screen, tmpls, "qb/quick_battle_fight", threshold=0.80):
            matched_fight, fight_pos = match_roi_center(
                screen, tmpls, "battle/battle_fight_btn_final", threshold=0.80
            )
            if matched_fight:
                self._qb_in_fight = True
                self.state.set_screen("qb_team", "tap_fight")
                self._emit("QB: using currently selected team -> FIGHT")
                if self.safe_tap_norm(fight_pos[0], fight_pos[1], label="FIGHT"):
                    self._sleep_jittered(1.5, "waiting for transition")
                    self._sleep_jittered(1.5, "entering quick battle")
                return

        qb_res = self._step_autobattle_fight(
            screen,
            tmpls,
            prefix="QB",
            on_win=_on_qb_win,
            can_fight=False,
            soul_fallback=True,
        )
        if qb_res is not None:
            if qb_res in ("auto_on", "auto_wait"):
                self._qb_in_fight = True
            return

        if match_roi(screen, tmpls, "battle/battle_presets_header", threshold=0.85):
            self.state.set_screen("qb_team", "close_preset_menu")
            self._emit("QB: preset menu appeared -> closing; set up the team manually")
            if self.safe_press("go_back"):
                self._sleep_jittered(1.0, "returning to team")
            return

        if match_roi(screen, tmpls, "screens/quick_battle_menu", threshold=0.72):
            if self._qb_in_fight:
                self._qb_in_fight = False
                rem = max(0, self.state.daily_tasks["quick_battle"]["remaining"] - 1)
                self.state.daily_tasks["quick_battle"]["remaining"] = rem
                self.state.save()
                self._emit(f"QB: battle complete (left={rem})")
            if self.state.daily_tasks["quick_battle"]["remaining"] <= 0:
                self.state.set_screen("qb_menu", "qb_done")
                self._emit("QB: Quick Battles complete -> Home")
                if self.safe_press("home_button", expect="screens/home"):
                    self._sleep_jittered(2.5, "returning Home")
                return
            self.state.set_screen("qb_menu", "open_1_battle")
            self._emit("QB: selecting 1 BATTLE")
            if self.safe_press(
                "qb_1_battle",
                expect=(
                    "qb/quick_battle_fight",
                    "battle/battle_fight_btn_final",
                    "battle/recharge_team_final",
                    "battle/recharge_souls_final",
                ),
            ):
                pass
            return

        if self.state.daily_tasks["quick_battle"]["remaining"] <= 0:
            if self.navigate("home", screen) == "moved":
                return
        elif self.navigate("quick_battle_menu", screen) == "moved":
            return

        if self._check_learned(screen):
            return

        self.state.set_screen("unknown", "waiting_unknown")
        self._sleep_jittered(2.0, "waiting for quick battle screen")

    def step_loop_fight(self, observation):
        focus = observation.focus
        if self.ctrl.game_package not in focus:
            self._emit("LOOP_FIGHT: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = observation.frame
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
            self._loop_fight_miss_streak = 0
            return
        if self._check_learned(screen, buckets=("error", "game")):
            self._loop_fight_miss_streak = 0
            return
        self._loop_fight_miss_streak += 1
        miss_limit = int(self._cfg("loops", "loop_fight_miss_limit", 3))
        if self._loop_fight_miss_streak >= miss_limit:
            self._loop_fight_miss_streak = 0
            self.state.set_screen("loop_fight_stopped", "non_fight_screen")
            self._emit("LOOP_FIGHT: not on fight screen -> stopping & alerting!")
            self._play_alert()
            self.set_mode("IDLE")
            return
        self.state.set_screen("unknown", "waiting_unknown")
        self._sleep_jittered(1.5, "verifying fight screen")

    def step_daily(self, observation):
        dt = self.state.daily_tasks
        if dt["battle"]["enabled"] and dt["battle"]["remaining"] > 0:
            return LoopHandoff("battle")
        if dt["quick_battle"]["enabled"] and dt["quick_battle"]["remaining"] > 0:
            return LoopHandoff("quick_battle")
        self._emit("DAILY: one-time tasks finished -> MAIN_MODE")
        self.set_mode("MAIN_MODE")

    def step_main(self, observation):
        mt = self.state.main_tasks
        if mt["packs"] and self.state.pack_cooldown_remaining() <= 0:
            return LoopHandoff("packs")
        if mt["quests"]:
            return LoopHandoff("quest")
        if self.state.auto_ads and self.state.ad_cooldown_remaining() <= 0:
            self._return_to_main = True
            self._emit("MAIN: Auto-Ads due -> switching to AD_MODE")
            self.set_mode("AD_MODE")
            return
        if mt["login"]:
            self._emit("MAIN: Login task not implemented yet")
        main_wait = float(self._cfg("loops", "main_wait_sec", 15.0))
        self._wait_with_screen_checks(observation, main_wait, "waiting for next main task")

    def step_check_timers(self, observation):
        focus = observation.focus
        if self.ctrl.game_package not in focus:
            self._emit("TIMERS: game not in foreground -> launching")
            self.ctrl.ensure_game_foreground()
            self._sleep_jittered(4.0, "waiting for game")
            return

        screen = observation.frame
        h, w = screen.shape[:2]
        tmpls = load_templates(
            [
                "screens/free_rewards_store",
                "screens/free_packs_tab",
                "ad_earn_free",
                "screens/ad_watch_screen",
                "ad_mystery_pack",
            ],
            screen_size=(w, h),
        )

        if self._timer_checked_packs and self._timer_checked_ads:
            nav = self.navigate("home", screen)
            if nav == "arrived":
                self.state.set_screen("home", "timers_complete")
                self._emit("TIMERS: Ads & Packs timers updated -> MAIN_MODE")
                self.set_mode("MAIN_MODE")
                return
            if nav == "moved":
                return

        if not self._timer_checked_packs:
            if match_roi(screen, tmpls, "screens/free_rewards_store", threshold=0.85) and match_roi(
                screen, tmpls, "screens/free_packs_tab", threshold=0.80
            ):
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
                self.safe_press("free_rewards_tab", expect="screens/free_rewards_store")
                return
            if self.navigate("free_packs_tab", screen) == "moved":
                return
        else:
            if match_roi(screen, tmpls, "screens/ad_watch_screen", threshold=0.85) or match_roi(
                screen, tmpls, "ad_mystery_pack", threshold=0.85
            ):
                if is_mystery_pack_greyed_out(screen):
                    self._read_and_save_ad_cooldown(screen)
                else:
                    self.state.set_ad_cooldown_seconds(0)
                    self._emit("TIMERS: Ads are Ready")
                self._timer_checked_ads = True
                self.safe_press("home_button", expect="screens/home")
                return
            if match_roi(screen, tmpls, "screens/free_rewards_store", threshold=0.85) and not match_roi(
                screen, tmpls, "screens/free_packs_tab", threshold=0.80
            ):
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
                if self.safe_swipe_norm(
                    0.85, 0.55, 0.25, 0.55, 400, label="scrolling Free Rewards"
                ):
                    self._sleep_jittered(1.5, "scrolling Free Rewards")
                return
            if self.navigate("free_rewards_store", screen) == "moved":
                return

        if self._check_learned(screen):
            return
        self.state.set_screen("unknown", "waiting_unknown")
        self._sleep_jittered(2.0, "waiting for timer screen")

    def run(self):
        self._emit(f"Started in {self.mode}")
        if self.requires_team_setup():
            self._emit(
                "Team setup reminder: the bot will use the currently selected team; it will not load presets"
            )
        while not self.stopped:
            if self.paused or self.mode == "IDLE":
                self.wake_event.wait(0.25)
                self.wake_event.clear()
                continue
            try:
                loop_name = self.mode_loops.get(self.mode)
                if loop_name is not None:
                    self._run_loop(loop_name)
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
        tk.Button(
            hdr_in,
            text="Learned",
            command=self.open_learned_editor,
            bg=self.BTN,
            fg=self.GOLD,
            activebackground=self.BTN_HOVER,
            activeforeground=self.TEXT,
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
        self.tower_summary_var = tk.StringVar(value=self.bot.tower_summary)
        tk.Label(
            t_row,
            textvariable=self.tower_summary_var,
            fg=self.TEXT,
            bg="#24211D",
            font=("Consolas", 9),
            padx=8,
            pady=2,
        ).pack(side="left")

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

        if self.bot.requires_team_setup() and not self._confirm_team_setup():
            self.bot.set_mode("IDLE")
            self.mode_var.set("IDLE")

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
        if self.bot.mode != mode and self.bot.requires_team_setup(mode) and not self._confirm_team_setup():
            return
        self.set_mode(mode)

    def _confirm_team_setup(self):
        return messagebox.askokcancel(
            "Check team setup",
            "Make sure the team you want is set up and selected in-game before continuing. "
            "The bot will use the current team and will not load presets.",
            parent=self.root,
        )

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

    def _on_learned_edited(self):
        self.bot.ctrl.reload_learned_if_changed()
        clear_template_cache()

    def open_learned_editor(self):
        LearnedEditor(self.root, on_change=self._on_learned_edited)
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

        self.tower_summary_var.set(self.bot.tower_summary)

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
        self.pause_btn.config(text="Pause", fg=self.TEXT)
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


class InstanceLauncher:
    def __init__(self, mode_arg="idle"):
        self.mode_arg = mode_arg
        self.root = tk.Tk()
        self.root.title("MK Mobile Bot — Instances")
        self.root.geometry("420x360")
        self.root.minsize(380, 280)
        self.root.configure(bg=BotHUD.BG)

        hdr = tk.Frame(self.root, bg=BotHUD.PANEL, highlightbackground=BotHUD.BORDER, highlightthickness=1)
        hdr.pack(fill="x", padx=12, pady=(12, 8))
        hdr_in = tk.Frame(hdr, bg=BotHUD.PANEL)
        hdr_in.pack(fill="x", padx=12, pady=8)

        tk.Label(
            hdr_in, text="MK Mobile Instances", fg=BotHUD.GOLD, bg=BotHUD.PANEL, font=("Bahnschrift", 12, "bold")
        ).pack(side="left")
        tk.Button(
            hdr_in,
            text="↻ Refresh",
            command=self.refresh_instances,
            bg=BotHUD.BTN,
            fg=BotHUD.TEXT,
            activebackground=BotHUD.BTN_HOVER,
            activeforeground=BotHUD.GOLD,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="right")
        tk.Button(
            hdr_in,
            text="Learned",
            command=lambda: LearnedEditor(self.root),
            bg=BotHUD.BTN,
            fg=BotHUD.GOLD,
            activebackground=BotHUD.BTN_HOVER,
            activeforeground=BotHUD.TEXT,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="right", padx=(0, 6))

        tk.Label(
            self.root,
            text="Click an instance to open a bot window:",
            fg=BotHUD.MUTED,
            bg=BotHUD.BG,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=(2, 6))

        self.list_frame = tk.Frame(self.root, bg=BotHUD.BG)
        self.list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        self.status_var = tk.StringVar(value="Scanning instances...")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            fg=BotHUD.MUTED,
            bg=BotHUD.PANEL,
            anchor="w",
            padx=12,
            pady=6,
            font=("Segoe UI", 9),
        ).pack(fill="x", side="bottom")

        self.refresh_instances()
        self.root.mainloop()

    def refresh_instances(self):
        for child in self.list_frame.winfo_children():
            child.destroy()
        items = discover_mumu_instances()
        for label, serial in items:
            tk.Button(
                self.list_frame,
                text=f"{label}   [{serial}]",
                command=lambda l=label, s=serial: self.launch_instance(l, s),
                bg=BotHUD.BTN,
                fg=BotHUD.TEXT,
                activebackground=BotHUD.BTN_HOVER,
                activeforeground=BotHUD.GOLD,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=BotHUD.BORDER,
                font=("Segoe UI", 10, "bold"),
                anchor="w",
                padx=12,
                pady=8,
                cursor="hand2",
            ).pack(fill="x", pady=4)
        self.status_var.set(f"Found {len(items)} instance(s)")

    def launch_instance(self, label, serial):
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serial", serial, "--mode", self.mode_arg])
        self.status_var.set(f"Launched {label} [{serial}]")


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
    elif serial is None:
        InstanceLauncher(mode_arg=args.mode)
    else:
        BotHUD(mode=start_mode, serial=serial)

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from mk_bot.bot import MKBot
from mk_bot.vision import is_loading_spinner_moving


def spinner_frame(angle):
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    center = (int(0.935 * 960), int(0.90 * 540))
    cv2.ellipse(frame, center, (14, 14), 0, angle, angle + 100, (255, 255, 255), 3)
    return frame


class LoadingDetectionTests(unittest.TestCase):
    def test_spinner_requires_motion_inside_bottom_right_circle(self):
        first = spinner_frame(0)
        moved = spinner_frame(90)

        self.assertTrue(is_loading_spinner_moving(first, moved))
        self.assertFalse(is_loading_spinner_moving(first, first.copy()))

    def test_fading_white_icon_is_detected(self):
        def icon(value):
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
            center = (int(0.935 * 960), int(0.90 * 540))
            cv2.circle(frame, center, 12, (value,) * 3, -1)
            return frame

        self.assertTrue(is_loading_spinner_moving(icon(0), icon(255)))
        self.assertTrue(is_loading_spinner_moving(icon(255), icon(0)))

    def test_white_percentage_band_rejects_dark_and_overbright(self):
        dark = np.zeros((540, 960, 3), dtype=np.uint8)
        tiny = dark.copy()
        tiny[int(0.90 * 540), int(0.935 * 960)] = 255
        self.assertFalse(is_loading_spinner_moving(dark, tiny))

        bright_a = np.full((540, 960, 3), 255, dtype=np.uint8)
        bright_b = bright_a.copy()
        bright_b[int(0.84 * 540) : int(0.96 * 540), int(0.90 * 960) : int(0.97 * 960)] = 200
        self.assertFalse(is_loading_spinner_moving(bright_a, bright_b))

    def test_loop_fight_stops_and_alerts_on_non_fight_screen(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "LOOP_FIGHT_MODE"
        bot._loop_fight_miss_streak = 2
        bot.ctrl = SimpleNamespace(
            game_package="game.package",
            ensure_game_foreground=lambda: None,
        )
        bot.state = SimpleNamespace(set_screen=lambda *args: None)
        bot._emit = lambda message: None
        bot._step_autobattle_fight = lambda *args, **kwargs: None
        bot._check_learned = lambda *args, **kwargs: False
        bot._sleep_jittered = lambda *args, **kwargs: None
        alerts = []
        modes = []
        bot._play_alert = lambda: alerts.append(True)
        bot.set_mode = lambda mode: modes.append(mode)

        obs = SimpleNamespace(
            focus="game.package.GameActivity",
            frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        )
        bot.step_loop_fight(obs)

        self.assertEqual(len(alerts), 1)
        self.assertEqual(modes, ["IDLE"])

    def test_refresh_resets_state_to_idle_and_bumps_cancel_gen(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "AD_MODE"
        bot.paused = True
        bot.stopped = False
        bot._cancel_gen = 3
        bot.wake_event = threading.Event()
        bot.ad_llm_calls = 9
        bot._ad_cap_stage = 2
        bot.ad_exit_hits = 4
        bot.ad_no_btn_count = 1
        bot._qb_in_fight = True
        bot._loop_fight_miss_streak = 2
        bot._learned_fail_counts = {"ad-1": 1}
        bot._daily_login_handled = True
        bot._return_to_main = True
        bot._timer_checked_packs = True
        bot._timer_checked_ads = True
        bot._loading_since = 5.0
        bot._loading_previous_frame = object()
        bot._loading_motion_streak = 2
        bot._restart_failed = True
        bot.loop_jobs = {}
        bot.ctrl = SimpleNamespace(
            _screen_size=(1920, 1080),
            _display_id=3,
            _sf_display_id="123",
            _load_all_learned=lambda: None,
            _load_claiming_rules=lambda: {"before_darkened": [], "after_darkened": []},
            _load_game_map=lambda: {"screens": {}, "transitions": {}},
        )
        bot.state = SimpleNamespace(
            in_battle_tower=True,
            battle_towers_done=2,
            set_screen=lambda *args: None,
        )
        bot._emit = lambda msg: None

        bot.refresh()

        self.assertEqual(bot.mode, "IDLE")
        self.assertFalse(bot.paused)
        self.assertEqual(bot._cancel_gen, 4)
        self.assertEqual(bot.ad_llm_calls, 0)
        self.assertFalse(bot._qb_in_fight)
        self.assertFalse(bot.state.in_battle_tower)
        self.assertEqual(bot.state.battle_towers_done, 0)
        self.assertTrue(bot.wake_event.is_set())

    def test_wait_for_expected_screen_extends_on_change_and_asks_ai_on_stall(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "TEST_MODE"
        bot.stopped = False
        bot.paused = False
        bot._cancel_gen = 0
        bot.wait_label = ""
        bot.wait_remaining = 0.0
        bot.wake_event = threading.Event()
        bot.wake_event.wait = lambda timeout=None: None
        bot._emit = lambda msg: None
        bot._guard_screen = lambda *args, **kwargs: False
        bot._check_learned = lambda *args, **kwargs: False

        f1 = np.zeros((100, 100, 3), dtype=np.uint8)
        f2 = np.full((100, 100, 3), 80, dtype=np.uint8)
        frames = [f1, f2, f2, f2, f2]
        idx = {"i": 0}

        def next_png():
            frame = frames[min(idx["i"], len(frames) - 1)]
            idx["i"] += 1
            ok, enc = cv2.imencode(".png", frame)
            self.assertTrue(ok)
            return enc.tobytes()

        bot.ctrl = SimpleNamespace(
            game_package="game.package",
            get_current_focus=lambda: "game.package.GameActivity",
            screencap=next_png,
        )
        ai_calls = []
        bot._ask_vision = lambda screen, reason: ai_calls.append(reason) or "rate_limited"

        with patch("mk_bot.bot.load_templates", return_value={}), patch(
            "mk_bot.bot.match_roi", return_value=False
        ):
            res = bot._wait_for_expected_screen(
                "screens/home",
                interval=0.01,
                max_idle_checks=2,
                max_total=10.0,
                ask_ai_on_stall=True,
                label="home",
            )

        self.assertFalse(res)
        self.assertEqual(len(ai_calls), 1)
        self.assertEqual(idx["i"], 4)

    def test_wait_for_expected_screen_retries_on_source_and_exits_on_redirect(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "TEST_MODE"
        bot.stopped = False
        bot.paused = False
        bot._cancel_gen = 0
        bot.wait_label = ""
        bot.wait_remaining = 0.0
        bot.wake_event = threading.Event()
        bot.wake_event.wait = lambda timeout=None: None
        bot._emit = lambda msg: None
        bot._guard_screen = lambda *args, **kwargs: False
        bot._check_learned = lambda *args, **kwargs: False

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".png", frame)
        self.assertTrue(ok)
        png = enc.tobytes()
        bot.ctrl = SimpleNamespace(
            game_package="game.package",
            get_current_focus=lambda: "game.package.GameActivity",
            screencap=lambda: png,
        )

        # 1. Redirected to another known screen -> exits immediately
        bot.detect_screen = lambda s: "home"
        with patch("mk_bot.bot.load_templates", return_value={}), patch(
            "mk_bot.bot.match_roi", return_value=False
        ):
            res = bot._wait_for_expected_screen(
                "screens/free_packs_tab",
                interval=0.01,
                max_idle_checks=6,
                source_screen="free_rewards_store",
                label="free_packs_tab",
            )
        self.assertFalse(res)

        # 2. Still on source_screen -> retries tap at idle_checks == 3
        retries = []
        bot.detect_screen = lambda s: "free_rewards_store"
        with patch("mk_bot.bot.load_templates", return_value={}), patch(
            "mk_bot.bot.match_roi", return_value=False
        ):
            bot._wait_for_expected_screen(
                "screens/free_packs_tab",
                interval=0.01,
                max_idle_checks=4,
                retry_action=lambda: retries.append(True),
                source_screen="free_rewards_store",
                label="free_packs_tab",
            )
        self.assertEqual(len(retries), 2)


if __name__ == "__main__":
    unittest.main()

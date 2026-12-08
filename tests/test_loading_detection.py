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

    def test_spinner_active_on_first_live_transition(self):
        bot = MKBot.__new__(MKBot)
        bot._loading_previous_frame = None
        bot._loading_motion_streak = 0
        self.assertFalse(bot._loading_spinner_is_active(spinner_frame(0), "GameActivity"))
        self.assertTrue(bot._loading_spinner_is_active(spinner_frame(90), "GameActivity"))

    def test_startup_loading_does_not_trigger_another_restart(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "TEST_MODE"
        bot._loading_since = 1.0
        bot._loading_previous_frame = None
        bot._loading_motion_streak = 0
        bot._restart_failed = False
        bot.wait_label = ""
        bot.wait_remaining = 0.0
        bot.wake_event = threading.Event()
        bot.wake_event.wait = lambda timeout=None: None
        bot._emit = lambda message: None
        bot._loading_spinner_is_active = lambda screen, focus: False
        bot.ctrl = SimpleNamespace(restart_game=lambda: self.fail("unexpected restart"))
        bot.state = SimpleNamespace(
            set_screen=lambda *args: None,
            bump_stat=lambda *args: None,
        )

        with patch("mk_bot.bot.is_loading_screen", return_value=True), patch(
            "mk_bot.bot.time.monotonic", return_value=30.0
        ):
            handled = bot._guard_screen(
                np.zeros((100, 100, 3), dtype=np.uint8),
                focus="GameActivity",
                loading_timeout=20.0,
                restart_on_stuck=False,
            )

        self.assertTrue(handled)

    def test_failed_restart_is_not_repeated_while_loading_persists(self):
        bot = MKBot.__new__(MKBot)
        bot.mode = "TEST_MODE"
        bot._loading_since = None
        bot._loading_previous_frame = None
        bot._loading_motion_streak = 0
        bot._restart_failed = True
        bot.wait_label = ""
        bot.wait_remaining = 0.0
        bot.wake_event = threading.Event()
        bot.wake_event.wait = lambda timeout=None: None
        bot._emit = lambda message: None
        bot._loading_spinner_is_active = lambda screen, focus: False
        bot.ctrl = SimpleNamespace(restart_game=lambda: self.fail("unexpected restart"))
        bot.state = SimpleNamespace(
            set_screen=lambda *args: None,
            bump_stat=lambda *args: None,
        )

        with patch("mk_bot.bot.is_loading_screen", return_value=True):
            handled = bot._guard_screen(
                np.zeros((100, 100, 3), dtype=np.uint8),
                focus="GameActivity",
            )

        self.assertTrue(handled)
        self.assertTrue(bot._restart_failed)

    def test_home_wait_disables_nested_loading_restarts(self):
        success, encoded = cv2.imencode(
            ".png", np.zeros((540, 960, 3), dtype=np.uint8)
        )
        self.assertTrue(success)
        bot = MKBot.__new__(MKBot)
        bot._restart_failed = False
        bot._loading_since = None
        bot._loading_previous_frame = None
        bot._loading_motion_streak = 0
        bot.stopped = False
        bot.paused = False
        bot.wake_event = threading.Event()
        bot._sleep_jittered = lambda duration, reason: None
        bot._emit = lambda message: None
        bot._check_learned = lambda screen, buckets=None: False
        guard_calls = []

        def guard(screen, focus="", **kwargs):
            guard_calls.append(kwargs)
            bot.stopped = True
            return True

        bot._guard_screen = guard
        bot.ctrl = SimpleNamespace(
            game_package="game.package",
            get_current_focus=lambda: "game.package.GameActivity",
            screencap=lambda: encoded.tobytes(),
        )

        bot._wait_for_home_after_restart(timeout=1.0)

        self.assertEqual(len(guard_calls), 1)
        self.assertEqual(guard_calls[0]["loading_timeout"], 1.0)
        self.assertFalse(guard_calls[0]["restart_on_stuck"])
        self.assertTrue(bot._restart_failed)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mk_bot.bot import DAILY_LOGIN_CARD_CENTERS, MKBot
from mk_bot.vision import clear_template_cache, load_templates


class DailyLoginBonusTests(unittest.TestCase):
    def setUp(self):
        clear_template_cache()
        width, height = 697, 391
        screen = np.full((height, width, 3), (24, 21, 18), dtype=np.uint8)
        templates = load_templates(
            ["daily/test_your_luck"], screen_size=(width, height)
        )
        title = templates["daily/test_your_luck"]
        x, y = 245, 42
        title_height, title_width = title.shape[:2]
        screen[y : y + title_height, x : x + title_width] = title
        self.screen = screen
        self.bot = MKBot.__new__(MKBot)
        self.bot._daily_login_handled = False
        self.bot.mode = "MAIN_MODE"
        self.bot.ctrl = SimpleNamespace(
            tap_norm=lambda x, y, min_delay=1.0: self.taps.append(
                (x, y, min_delay)
            )
        )
        self.bot.state = SimpleNamespace(
            set_screen=lambda name, action: self.states.append((name, action))
        )
        self.bot._emit = lambda message: None
        self.bot._sleep_jittered = lambda duration, reason: None
        self.taps = []
        self.states = []

    def test_selects_one_random_card_and_waits_for_screen_to_leave(self):
        with patch("mk_bot.bot.random.randrange", return_value=7):
            self.assertTrue(self.bot._handle_daily_login_bonus(self.screen))
        self.assertEqual(self.taps, [(*DAILY_LOGIN_CARD_CENTERS[7], 0.3)])
        self.assertEqual(self.states, [("daily_login_bonus", "choose_card_8")])

        with patch("mk_bot.bot.random.randrange", return_value=3):
            self.assertTrue(self.bot._handle_daily_login_bonus(self.screen))
        self.assertEqual(len(self.taps), 2)

        self.assertFalse(
            self.bot._handle_daily_login_bonus(np.zeros_like(self.screen))
        )
        with patch("mk_bot.bot.random.randrange", return_value=0):
            self.assertTrue(self.bot._handle_daily_login_bonus(self.screen))
        self.assertEqual(len(self.taps), 3)


if __name__ == "__main__":
    unittest.main()

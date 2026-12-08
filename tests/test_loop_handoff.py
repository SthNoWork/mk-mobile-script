import unittest

import cv2
import numpy as np

from mk_bot.bot import LoopHandoff, LoopJob, MKBot, ScreenObservation
from mk_bot.device import DeviceController


def encode_frame(value):
    success, encoded = cv2.imencode(
        ".png", np.full((8, 8, 3), value, dtype=np.uint8)
    )
    if not success:
        raise RuntimeError("Could not encode test frame")
    return encoded.tobytes()


class FakeController:
    def __init__(self, frames):
        self.frames = list(frames)

    def screencap(self):
        return self.frames.pop(0)

    def get_current_focus(self):
        return "GameActivity"


class FakeBot:
    def __init__(self, frames):
        self.ctrl = FakeController(frames)
        self._active_loop = None
        self._active_observation = None
        self.loop_jobs = {}
        self.guarded_values = []

    def _guard_screen(self, frame, focus=""):
        self.guarded_values.append(int(frame[0, 0, 0]))
        return False

    def _run_loop(self, name, observation):
        return self.loop_jobs[name].run(observation)


class LoopHandoffTests(unittest.TestCase):
    def test_action_handoff_refreshes_and_guards_frame(self):
        bot = FakeBot([encode_frame(0), encode_frame(255)])

        def parent_handler(observation):
            observation.refresh_required = True
            return LoopHandoff("child")

        def child_handler(observation):
            self.assertEqual(int(observation.frame[0, 0, 0]), 255)
            observation.record("child", "quest_map", "opened")

        parent = LoopJob(bot, "parent", parent_handler)
        child = LoopJob(bot, "child", child_handler)
        bot.loop_jobs.update(parent=parent, child=child)

        observation = parent.run()

        self.assertEqual(bot.guarded_values, [0, 255])
        self.assertEqual(parent.last_detected_screen, "quest_map")
        self.assertEqual(child.last_detected_screen, "quest_map")
        self.assertFalse(observation.refresh_required)
        self.assertEqual(observation.job_stack, [])

    def test_recursive_handoff_is_rejected(self):
        bot = FakeBot([encode_frame(0)])
        first = LoopJob(bot, "first", lambda observation: LoopHandoff("second"))
        second = LoopJob(bot, "second", lambda observation: LoopHandoff("first"))
        bot.loop_jobs.update(first=first, second=second)

        with self.assertRaisesRegex(RuntimeError, "Recursive loop handoff"):
            first.run()

        self.assertEqual(bot._active_loop, None)
        self.assertEqual(bot._active_observation, None)

    def test_handoff_without_action_reuses_observation(self):
        bot = FakeBot([])
        shared_frame = np.full((8, 8, 3), 127, dtype=np.uint8)
        shared_observation = ScreenObservation(shared_frame, "GameActivity")

        def parent_handler(observation):
            return LoopHandoff("child")

        def child_handler(observation):
            self.assertIs(observation, shared_observation)
            self.assertIs(observation.frame, shared_frame)
            observation.record("child", "home", "recognized")

        parent = LoopJob(bot, "parent", parent_handler)
        child = LoopJob(bot, "child", child_handler)
        bot.loop_jobs.update(parent=parent, child=child)

        parent.run(shared_observation)

        self.assertEqual(child.last_detected_screen, "home")
        self.assertEqual(bot.guarded_values, [])

    def test_device_actions_mark_observation_stale(self):
        controller = DeviceController.__new__(DeviceController)
        controller.game_package = "game.package"
        controller.controls = {"back": {"type": "keyevent", "keycode": 4}}
        notified = []
        owner = MKBot.__new__(MKBot)
        observation = ScreenObservation(np.zeros((8, 8, 3), dtype=np.uint8), "game")
        owner._active_observation = observation

        def observe_action(action):
            notified.append(action)
            owner._mark_observation_stale(action)

        controller.action_observer = observe_action
        controller._adb = lambda *args, **kwargs: b""
        controller.get_screen_size = lambda: (100, 100)

        controller.press("back", min_delay=0)
        controller.tap_norm(0.5, 0.5, min_delay=0)
        controller.swipe_norm(0.1, 0.1, 0.9, 0.9, 100, min_delay=0)
        controller.restart_game()

        self.assertEqual(
            notified,
            ["keyevent", "tap", "swipe", "force_stop", "launch_game"],
        )
        self.assertTrue(observation.refresh_required)
        self.assertEqual(observation.last_device_action, "launch_game")


if __name__ == "__main__":
    unittest.main()

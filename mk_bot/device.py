import json
import os
import random
import re
import shutil
import socket
import subprocess
import time

BASE_DIR = os.path.dirname(__file__)
STATE_PATH = os.path.join(BASE_DIR, "state.json")
LEARNED_DIR = os.path.join(BASE_DIR, "learned")
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")
LEARNED_BUCKETS = ("error", "game", "ad")


def state_path_for_serial(serial):
    if not serial or serial == "127.0.0.1:16384":
        return STATE_PATH
    tag = serial.split(":")[-1] if serial.startswith("127.0.0.1:") else re.sub(r"[^a-zA-Z0-9_-]+", "_", serial)
    return os.path.join(BASE_DIR, f"state_{tag}.json")


def _find_mumu_manager():
    exe = shutil.which("MuMuManager") or shutil.which("MuMuManager.exe")
    if exe:
        return exe
    for p in (
        r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\MuMuManager.exe",
        r"C:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
        r"D:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\MuMuManager.exe",
        r"D:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    ):
        if os.path.isfile(p):
            return p
    return None


def discover_mumu_instances(adb_bin=None):
    found = {}
    mgr = _find_mumu_manager()
    if mgr:
        try:
            res = subprocess.run([mgr, "info", "-v", "all"], capture_output=True, text=True, timeout=4, check=False)
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout)
                entries = list(data.values()) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    port = item.get("adb_port")
                    if not port:
                        continue
                    host = item.get("adb_host_ip") or "127.0.0.1"
                    serial = f"{host}:{port}"
                    name = item.get("name") or f"MuMu #{int(item.get('index', 0)) + 1}"
                    found[serial] = f"{name} ({port})"
        except Exception:
            pass

    seen_ports = set()
    adb = adb_bin or shutil.which("adb") or os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe")
    if adb:
        try:
            res = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=3, check=False)
            for line in res.stdout.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "device":
                    serial = parts[0]
                    if serial.startswith("emulator-"):
                        try:
                            emu_port = int(serial.split("-")[1])
                            idx = (emu_port - 5554) // 2
                            if 0 <= idx < 8:
                                seen_ports.add(16384 + 32 * idx)
                                if serial not in found:
                                    found[serial] = f"MuMu #{idx + 1} ({serial})"
                                continue
                        except ValueError:
                            pass
                    if serial not in found:
                        port_tag = serial.split(":")[-1] if ":" in serial else serial
                        found[serial] = f"ADB ({port_tag})"
        except Exception:
            pass

    for i in range(8):
        port = 16384 + 32 * i
        if port in seen_ports:
            continue
        serial = f"127.0.0.1:{port}"
        if serial in found:
            continue
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.12):
                found[serial] = f"MuMu #{i + 1} ({port})"
        except OSError:
            pass

    if not found:
        return [("MuMu #1 (16384)", "127.0.0.1:16384")]
    return [(lbl, ser) for ser, lbl in found.items()]


def format_duration(seconds):
    sec = int(max(0, round(seconds)))
    if sec <= 0:
        return "Ready"
    if sec >= 86400:
        d = sec // 86400
        h = (sec % 86400) // 3600
        return f"{d}d {h}h"
    if sec >= 3600:
        h = sec // 3600
        m = (sec % 3600) // 60
        return f"{h}h {m}m"
    if sec >= 60:
        return f"{sec // 60}m"
    return f"{sec}s"


def format_hms(seconds):
    sec = int(max(0, round(seconds)))
    if sec <= 0:
        return "Ready"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class DeviceController:
    def __init__(self, config_path=None, serial=None):
        if config_path is None:
            config_path = os.path.join(BASE_DIR, "controls.json")
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self._config_serial = cfg["adb_serial"]
        self.serial = serial or self._config_serial
        self.game_package = cfg["game_package"]
        self.controls = cfg["controls"]
        self._learned_mtimes = {}
        self.learned_screens = {}
        self._load_all_learned()
        self.claiming_rules = self._load_claiming_rules()
        self.game_map = self._load_game_map()
        self.settings = self._load_settings()
        self.adb_bin = shutil.which("adb") or os.path.expandvars(
            r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
        )
        self._screen_size = None
        self._display_id = None
        self._sf_display_id = None
        self.action_observer = None
        if ":" in self.serial:
            subprocess.run([self.adb_bin, "connect", self.serial], capture_output=True, check=False)

    def _notify_action(self, action):
        if self.action_observer is not None:
            self.action_observer(action)

    def switch_serial(self, serial):
        self.serial = serial
        self._screen_size = None
        self._display_id = None
        self._sf_display_id = None
        if ":" in self.serial:
            subprocess.run([self.adb_bin, "connect", self.serial], capture_output=True, check=False)

    def _resolve_sf_display_id(self, display_id):
        try:
            out = self._adb("shell", "dumpsys", "display")
        except Exception:
            return None
        m = re.search(rf"displayId={display_id}\b[^}}]*uniqueId='local:(\d+)'", out)
        if not m:
            m = re.search(rf"displayId={display_id}\b.*local:(\d+)", out)
        return m.group(1) if m else None

    def _set_active_display(self, display_id):
        if display_id is None or display_id == 0:
            self._display_id = None
            self._sf_display_id = None
        elif display_id != self._display_id or self._sf_display_id is None:
            self._display_id = display_id
            self._sf_display_id = self._resolve_sf_display_id(display_id)

    def _input_prefix(self):
        did = getattr(self, "_display_id", None)
        return ("-d", str(did)) if did is not None else ()

    def _learned_json_path(self, bucket):
        return os.path.join(LEARNED_DIR, f"{bucket}.json")

    def _load_all_learned(self):
        for bucket in LEARNED_BUCKETS:
            path = self._learned_json_path(bucket)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.learned_screens[bucket] = dict(data) if isinstance(data, dict) else {}
                self._learned_mtimes[bucket] = os.path.getmtime(path)
            except Exception:
                self.learned_screens[bucket] = {}
                self._learned_mtimes[bucket] = None

    def _load_claiming_rules(self):
        path = os.path.join(CONFIGS_DIR, "claiming.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {
                    "before_darkened": list(data.get("before_darkened", [])),
                    "after_darkened": list(data.get("after_darkened", [])),
                }
        except Exception:
            pass
        return {"before_darkened": [], "after_darkened": []}

    def _load_game_map(self):
        path = os.path.join(CONFIGS_DIR, "game_map.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {
                    "screens": dict(data.get("screens", {})),
                    "transitions": dict(data.get("transitions", {})),
                }
        except Exception:
            pass
        return {"screens": {}, "transitions": {}}

    def _load_settings(self):
        path = os.path.join(CONFIGS_DIR, "settings.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def reload_learned_if_changed(self):
        changed = False
        for bucket in LEARNED_BUCKETS:
            path = self._learned_json_path(bucket)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if mtime != self._learned_mtimes.get(bucket):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        self.learned_screens[bucket] = dict(data)
                        self._learned_mtimes[bucket] = mtime
                        changed = True
                except Exception:
                    pass
        return changed

    def save_learned_bucket(self, bucket, deleted_key=None):
        os.makedirs(LEARNED_DIR, exist_ok=True)
        path = self._learned_json_path(bucket)
        merged = dict(self.learned_screens.get(bucket, {}))
        try:
            with open(path, "r", encoding="utf-8") as f:
                disk = json.load(f)
            if isinstance(disk, dict):
                for k, v in disk.items():
                    if k not in merged:
                        merged[k] = v
        except Exception:
            pass
        if deleted_key:
            merged.pop(deleted_key, None)
        self.learned_screens[bucket] = merged
        with open(path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
            f.write("\n")
        try:
            self._learned_mtimes[bucket] = os.path.getmtime(path)
        except OSError:
            pass

    def save_config(self):
        data = {
            "adb_serial": self._config_serial,
            "game_package": self.game_package,
            "controls": self.controls,
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")

    def _adb(self, *args, binary=False):
        cmd = [self.adb_bin, "-s", self.serial, *args]
        res = subprocess.run(cmd, capture_output=True, check=True)
        return res.stdout if binary else res.stdout.decode("utf-8", errors="replace")

    def get_screen_size(self):
        if self._screen_size is not None:
            return self._screen_size
        out = self._adb("shell", "wm", "size")
        matches = re.findall(r"(\d+)x(\d+)", out)
        if not matches:
            raise RuntimeError(f"Could not parse wm size output: {out!r}")
        w, h = map(int, matches[-1])
        if w < h:
            w, h = h, w
        self._screen_size = (w, h)
        return self._screen_size

    def tap_norm(self, x, y, min_delay=1.0):
        w, h = self.get_screen_size()
        jx = random.choice((-1, 1)) * random.randint(4, 8)
        jy = random.choice((-1, 1)) * random.randint(4, 8)
        px = max(0, min(w - 1, int(x * w) + jx))
        py = max(0, min(h - 1, int(y * h) + jy))
        self._adb("shell", "input", *self._input_prefix(), "tap", str(px), str(py))
        self._notify_action("tap")
        if min_delay > 0:
            time.sleep(min_delay)

    def swipe_norm(self, x1, y1, x2, y2, duration_ms=350, min_delay=1.0):
        w, h = self.get_screen_size()
        px1 = max(0, min(w - 1, int(x1 * w)))
        py1 = max(0, min(h - 1, int(y1 * h)))
        px2 = max(0, min(w - 1, int(x2 * w)))
        py2 = max(0, min(h - 1, int(y2 * h)))
        self._adb("shell", "input", *self._input_prefix(), "swipe", str(px1), str(py1), str(px2), str(py2), str(duration_ms))
        self._notify_action("swipe")
        if min_delay > 0:
            time.sleep(min_delay)

    def press(self, name, min_delay=1.0):
        ctrl = self.controls[name]
        if ctrl["type"] == "keyevent":
            self._adb("shell", "input", *self._input_prefix(), "keyevent", str(ctrl["keycode"]))
            self._notify_action("keyevent")
            if min_delay > 0:
                time.sleep(min_delay)
        elif ctrl["type"] == "tap_norm":
            self.tap_norm(ctrl["x"], ctrl["y"], min_delay=min_delay)
        else:
            raise ValueError(f"Unknown control type: {ctrl['type']}")

    def screencap(self):
        magic = b"\x89PNG\r\n\x1a\n"
        cmd = (
            ("exec-out", "screencap", "-d", self._sf_display_id, "-p")
            if self._sf_display_id
            else ("exec-out", "screencap", "-p")
        )
        raw = b""
        for attempt in range(3):
            raw = self._adb(*cmd, binary=True)
            idx = raw.find(magic)
            if idx != -1:
                return raw[idx:]
            if attempt < 2:
                time.sleep(0.2)
        return raw

    def get_current_focus(self):
        out = self._adb("shell", "dumpsys", "window")
        displays = []
        cur_focus = ""
        focused_app = ""
        first_focus = ""
        non_null_focus = ""
        for line in out.splitlines():
            if "mCurrentFocus=" in line:
                cur_focus = line.strip()
                focused_app = ""
                if not first_focus:
                    first_focus = cur_focus
                if "=null" not in cur_focus and not non_null_focus:
                    non_null_focus = cur_focus
            elif "mFocusedApp=" in line:
                focused_app = line.strip()
            elif "displayId=" in line:
                m = re.search(r"displayId=(\d+)", line)
                if m:
                    displays.append((int(m.group(1)), cur_focus, focused_app))
                    cur_focus = ""
                    focused_app = ""

        for did, cf, fa in displays:
            if self.game_package in cf or self.game_package in fa:
                self._set_active_display(did)
                return cf if self.game_package in cf else fa

        if self._display_id is not None:
            for did, cf, fa in displays:
                if did == self._display_id and (
                    (cf and "=null" not in cf) or (fa and "=null" not in fa)
                ):
                    return cf if (cf and "=null" not in cf) else fa

        self._set_active_display(None)
        return non_null_focus or first_focus

    def restart_game(self):
        self._display_id = None
        self._sf_display_id = None
        self._adb("shell", "am", "force-stop", self.game_package)
        self._notify_action("force_stop")
        self._adb(
            "shell",
            "monkey",
            "-p",
            self.game_package,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )
        self._notify_action("launch_game")


class BotState:
    def __init__(self, path=STATE_PATH):
        self.path = path
        self.screen_observer = None
        self.auto_ads = False
        self.spend_souls_recharge = False
        self.current_screen = "unknown"
        self.ad_next_check_ts = 0.0
        self.pack_next_check_ts = 0.0
        self.daily_pack_next_check_ts = 0.0
        self.bronze_pack_next_check_ts = 0.0
        self.next_restart_ts = time.time() + random.uniform(4 * 3600, 6 * 3600)
        self.battle_towers_done = 0
        self.battle_tower_target = 6
        self.in_battle_tower = False
        self.main_tasks = {
            "packs": True,
            "quests": True,
            "login": False,
            "restart_game": True,
        }
        self.daily_tasks = {
            "battle": {"enabled": True, "remaining": 6},
            "quick_battle": {"enabled": False, "remaining": 3},
            "bronze_pack": {"enabled": False, "remaining": 2},
            "login": {"enabled": False, "remaining": 2},
        }
        self.stats = {
            "quests_claimed": 0,
            "ads_watched": 0,
            "battle_towers": 0,
            "errors_handled": 0,
            "llm_calls": 0,
        }
        self.last_action = ""
        self.last_updated_ts = 0.0
        self.load()
        self.save()

    def load(self):
        if not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        self.auto_ads = bool(data.get("auto_ads", False))
        self.spend_souls_recharge = bool(data.get("spend_souls_recharge", False))
        self.current_screen = str(data.get("current_screen", "unknown"))
        self.ad_next_check_ts = float(data.get("ad_next_check_ts", 0.0))
        self.pack_next_check_ts = float(data.get("pack_next_check_ts", 0.0))
        self.daily_pack_next_check_ts = float(data.get("daily_pack_next_check_ts", 0.0))
        self.bronze_pack_next_check_ts = float(data.get("bronze_pack_next_check_ts", 0.0))
        nr = float(data.get("next_restart_ts", 0.0))
        if nr > time.time():
            self.next_restart_ts = nr
        self.battle_towers_done = int(data.get("battle_towers_done", 0))
        self.in_battle_tower = bool(data.get("in_battle_tower", False))
        mt = data.get("main_tasks")
        if isinstance(mt, dict):
            for k in self.main_tasks:
                if k in mt:
                    self.main_tasks[k] = bool(mt[k])
        dt = data.get("daily_tasks")
        if isinstance(dt, dict):
            for k in self.daily_tasks:
                if isinstance(dt.get(k), dict):
                    self.daily_tasks[k]["enabled"] = bool(dt[k].get("enabled", self.daily_tasks[k]["enabled"]))
                    self.daily_tasks[k]["remaining"] = max(0, int(dt[k].get("remaining", self.daily_tasks[k]["remaining"])))
        st = data.get("stats")
        if isinstance(st, dict):
            for k in self.stats:
                if k in st:
                    self.stats[k] = int(st[k])
        self.last_action = str(data.get("last_action", ""))
        self.last_updated_ts = float(data.get("last_updated_ts", 0.0))

    def save(self):
        self.last_updated_ts = time.time()
        data = {
            "auto_ads": self.auto_ads,
            "spend_souls_recharge": self.spend_souls_recharge,
            "current_screen": self.current_screen,
            "ad_next_check_ts": self.ad_next_check_ts,
            "pack_next_check_ts": self.pack_next_check_ts,
            "daily_pack_next_check_ts": self.daily_pack_next_check_ts,
            "bronze_pack_next_check_ts": self.bronze_pack_next_check_ts,
            "next_restart_ts": self.next_restart_ts,
            "battle_towers_done": self.battle_towers_done,
            "in_battle_tower": self.in_battle_tower,
            "main_tasks": self.main_tasks,
            "daily_tasks": self.daily_tasks,
            "stats": self.stats,
            "last_action": self.last_action,
            "last_updated_ts": self.last_updated_ts,
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")

    def ad_cooldown_remaining(self):
        return max(0.0, self.ad_next_check_ts - time.time())

    def set_ad_cooldown_seconds(self, seconds):
        sec = float(seconds)
        if sec <= 0:
            self.ad_next_check_ts = time.time()
        else:
            clamped = max(300.0, min(7 * 86400.0, sec))
            self.ad_next_check_ts = time.time() + clamped
        self.save()

    def pack_cooldown_remaining(self):
        return max(0.0, self.pack_next_check_ts - time.time())

    def set_pack_cooldown_seconds(self, daily_seconds, bronze_seconds):
        now = time.time()
        d_raw = float(daily_seconds)
        b_raw = float(bronze_seconds)
        d_clamped = 0.0 if d_raw <= 0 else max(300.0, min(86400.0, d_raw))
        b_clamped = 0.0 if b_raw <= 0 else max(300.0, min(14400.0, b_raw))
        self.daily_pack_next_check_ts = now + d_clamped
        self.bronze_pack_next_check_ts = now + b_clamped
        self.pack_next_check_ts = now + min(d_clamped, b_clamped)
        self.save()

    def set_screen(self, screen_name, action=None):
        self.current_screen = screen_name
        if action is not None:
            self.last_action = action
        if self.screen_observer is not None:
            self.screen_observer(screen_name, action)
        self.save()

    def bump_stat(self, key):
        if key in self.stats:
            self.stats[key] += 1
            self.save()

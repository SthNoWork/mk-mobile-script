# MK Mobile Hybrid Automation Plan (Local Vision + OpenRouter Fallback)

> **Disclaimer:** Automating gameplay, quests, or ad rewards in *Mortal Kombat Mobile* violates Warner Bros. Games' Terms of Service and carries account flag or permanent ban risks. Use randomized delays, natural coordinate jitter, and conservative polling intervals.

## 1. Architecture Overview

This setup bridges a PC Python controller to your official **Android Studio AVD (`Medium_Phone_API_37.0`)** over **ADB**. It splits automation into two distinct modes so routine 1-hour quest loops run locally for free while an OpenRouter vision LLM steps in only for deceptive ad screens or unexpected pop-ups.

```
[ Android Studio AVD (1280x720 Landscape) ] <--- ADB (emulator-5554) ---> [ Python State Machine ]
                                                                                    |
                                                +-----------------------------------+-----------------------------------+
                                                |                                                                       |
                                      [ Local Fast Layer ]                                                  [ OpenRouter Vision LLM ]
                            (JSON controls, OpenCV templates, ADB checks)                              (Ads, countdowns & stuck recovery)
```

### Runtime Loop Contract

Each mode is dispatched through its own `LoopJob`. A top-level tick captures one `ScreenObservation` containing the frame and foreground focus, runs the shared loading/error guard, then passes that observation to the mode handler. A handler can return a `LoopHandoff` to delegate to another job. Device input marks the observation stale; before a handoff, the framework captures and guards a fresh frame rather than sending the next job stale context. Standard press, tap, and swipe helpers re-check the screen guard before acting.

Each loop retains its last recognized screen and its own unknown-screen recovery state. Recovery-capable loops press Back one time and inspect the next observation; if the screen is unchanged, they ask OpenRouter rather than repeating Back blindly. Recursive handoffs are rejected. Refreshing or switching emulator instances clears stored loop history.

The global screen guard also recognizes the once-daily **Test Your Luck** login bonus and selects one of its eight cards at random. It will not select another card while that screen remains visible.

### Project Structure

```
mk_bot/
├── controls.json        # Named actions (keyevents & normalized 0.0-1.0 tap coordinates)
├── templates/           # Cropped PNG reference images (quest claim, repeat, known X icons)
└── bot.py               # ADB wrapper, state machine, local matcher, OpenRouter fallback
```

## 2. Configuration (`controls.json`)

Store all fixed UI positions as **normalized ratios (`0.0` to `1.0`)** so landscape (`1280x720`) coordinates stay accurate regardless of window scaling, alongside Android keyevents like `go_back`.

```json
{
  "adb_serial": "emulator-5554",
  "game_package": "com.wb.goog.mkx",
  "controls": {
    "go_back": { "type": "keyevent", "keycode": 4 },
    "top_right_close": { "type": "tap_norm", "x": 0.94, "y": 0.05 },
    "top_left_close": { "type": "tap_norm", "x": 0.06, "y": 0.05 },
    "quest_claim": { "type": "tap_norm", "x": 0.82, "y": 0.86 },
    "quest_repeat": { "type": "tap_norm", "x": 0.78, "y": 0.88 },
    "quest_start": { "type": "tap_norm", "x": 0.85, "y": 0.88 }
  }
}
```

### Controller Helper Pattern (`press(name)`)

* Queries live landscape dimensions (`1280x720`) via `adb -s emulator-5554 shell wm size`.
* Converts `tap_norm` ratios to pixels (`px = int(x * width)`) and adds small random jitter (`±4–8 px`) before sending `adb -s emulator-5554 shell input tap <px> <py>`.
* Executes `keyevent` actions via `adb -s emulator-5554 shell input keyevent 4` (`press("go_back")`).

## 3. State Machine & Two-Mode Workflow

### Mode A: Quest Watcher (`QUEST_MODE`) — Zero AI Calls by Default

1. **Poll Interval:** Captures a screenshot every `30–60` seconds via `adb -s emulator-5554 exec-out screencap -p`.
2. **Local Template Match:** Uses OpenCV (`cv2.matchTemplate`) to detect quest completion/claim buttons.
   * When matched, runs the `press("quest_claim")` -> `press("quest_repeat")` -> `press("quest_start")` sequence with `1.0–2.0s` human-like delays between steps.
   * On the quest map, towers are detected from yellow diamond markers; green hue above a marker means the quest is ongoing, otherwise the tower is tapped by relative position. Marker location maps to a tower number for logging.
3. **Random Popup / Unknown Menu Recovery:**
   * If the screen does not match expected quest/home templates for `3` consecutive checks (`~90–120s`), capture one screenshot and query the OpenRouter vision LLM to decide whether to call `press("go_back")` or tap a specific dismiss button to return to the quest map.

### Mode B: Ad-Watching Cycle (`AD_MODE`) — 5-Second Poll

1. **Entry Trigger:** Activated when you tap **Watch Ad** in the emulator (or when the script detects a full-screen ad / non-quest screen).
2. **5-Second Loop (`while in AD_MODE`):**
   * **Step 1 — Foreground App Guard (`0 ms`, free):**
     Run `adb -s emulator-5554 shell dumpsys window | findstr mCurrentFocus`. If a premature tap opened the Play Store (`com.android.vending`) or Chrome, immediately call `press("go_back")` and wait `2s`.
   * **Step 2 — Fast Local Check (`~50 ms`, free):**
     Scan top-left and top-right corners for high-confidence `X` / `>>` templates or OCR words (`Skip`, `Close`).
   * **Step 3 — OpenRouter Vision LLM Fallback (every `5s` when ambiguous/countdown):**
     Send the screenshot to OpenRouter when no clear local match is found or when a timer/fake-`X` might be present.
3. **Exit Condition:** Once the game reward screen or quest menu is detected for `2–3` consecutive checks (`10–15s`), switch back to `QUEST_MODE`.

## 4. OpenRouter Vision Prompt & Model Fallback

### Model Priority List (`extra_body.models`)

Configure an ordered fallback array in OpenRouter so overloaded endpoints fail over automatically without stalling the 5-second loop:

1. Primary fast vision model (`google/gemini-2.5-flash`)
2. Secondary vision backup (`qwen/qwen2.5-vl-72b-instruct`)
3. Budget/free fallback (`openrouter/free`)

### Strict JSON Decision Prompt

Instruct the model to return **only** valid JSON using normalized `0.0–1.0` coordinates:

```text
You are inspecting an Android mobile game screenshot.
Rules:
1. If an ad video is still playing, a countdown timer is active, or a reward progress bar is incomplete, return:
   {"action": "wait"}
2. If an external app store or browser is open, return:
   {"action": "back"}
3. If a popup asks to "Resume Video" or "Keep Watching" to keep the reward, return its tap coordinates.
4. Only if the ad is finished or safely skippable without losing the reward, return:
   {"action": "tap", "x": 0.0-1.0, "y": 0.0-1.0}

Return valid JSON only. No markdown or explanation.
```

## 5. Stability & Anti-Crash Guardrails

* **AVD Configuration (`Medium_Phone_API_37.0`):**
  * Resolution: `720x1280` (`1280x720` in game landscape), `240 DPI`, `4 CPU cores`, `4096 MB RAM`.
  * Close the main Android Studio IDE window once the AVD is booted to free up host RAM.
* **Loading Detection:** The bottom-right spinner must show circular motion across consecutive captures; a static bright spot is not sufficient. During a restart, startup loading gets the full home-detection timeout without triggering another restart, and a failed restart is not repeated until a recognized screen appears.
* **LLM Call Cap:** Limit ad mode to max `12` LLM calls per ad (`~60s`) before falling back to `press("go_back")` so a frozen screen never drains API credits.
* **Scheduled App Restart:** Every `4–6` hours, force-stop and relaunch `com.wb.goog.mkx` via ADB (`adb -s emulator-5554 shell am force-stop com.wb.goog.mkx`) to clear ad SDK memory bloat before long sessions degrade.

## 6. Step-by-Step Build Checklist

* [x] **Step 1:** Set up Android Studio AVD at `720x1280` / `4096 MB` RAM, verify ADB (`emulator-5554`), and log into *Mortal Kombat Mobile*.
* [ ] **Step 2:** Create `controls.json` and test `DeviceController.press("go_back")` and normalized taps on your live AVD.
* [ ] **Step 3:** Capture PNG templates (`templates/`) for your 1-hour quest claim/repeat buttons and verify the local `QUEST_MODE` loop.
* [ ] **Step 4:** Add `AD_MODE` (`5s` interval) with foreground app checks and the OpenRouter JSON decision handler.
* [ ] **Step 5:** Add randomized timing jitter (`±0.4–1.0s`) and periodic game restarts for multi-hour stability.

---

*Signed,*  
**Gemini** (Google AI)
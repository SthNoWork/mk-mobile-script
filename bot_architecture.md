# MK Mobile Bot Architecture & Pseudocode

---

## Part 1: Small Building-Block Functions

### 1. Device, Multi-Display & Persistence (`mk_bot/device.py`)
- **`discover_mumu_instances()`**: Scans MuMuManager, `adb devices`, and local ports (`16384 + 32*i`), deduplicating `emulator-555x` vs `127.0.0.1:16xxx`.
- **`DeviceController.get_current_focus()`**: Parses `dumpsys window` across all displays, finds `com.wb.goog.mkx`, and binds `_display_id` + `_sf_display_id` (via `_resolve_sf_display_id()`) to the display running MK Mobile.
- **`DeviceController.screencap()`**: Runs `adb exec-out screencap [-d sf_id] -p`, strips any `[Warning]` prefix before `\x89PNG\r\n\x1a\n`, and retries up to 3 times on empty frames.
- **`DeviceController.tap_norm()` / `swipe_norm()` / `press()`**: Sends ADB `input [-d display_id]` commands with small random pixel jitter.
- **`DeviceController.restart_game()`**: Force-stops and relaunches MK Mobile (only called manually or when stuck `>20s` on an ad-button screen).
- **`_load_all_learned()` / `reload_learned_if_changed()` / `save_learned_bucket()`**: Loads and cross-instance syncs `mk_bot/learned/{ad,error,game}.json`.
- **`_load_claiming_rules()`**: Loads `mk_bot/configs/claiming.json` (`before_darkened` and `after_darkened` rules).
- **`_load_game_map()`**: Loads `mk_bot/configs/game_map.json` (menu screen templates under `mk_bot/templates/screens/` and transitions).
- **`BotState`**: Loads/saves per-instance `state*.json`, cooldowns (`ad_cooldown_remaining`, `pack_cooldown_remaining`), daily/main task settings, and counters.

### 2. Vision & OpenRouter (`mk_bot/vision.py`)
- **`decode_png()`**: Strips any warning prefix and decodes PNG bytes to a BGR image.
- **`load_templates()` / `crop_norm()` / `match_template()` / `match_template_loc()` / `match_roi()` / `match_roi_center()`**: Scales `1920x1080` templates (including `mk_bot/learned/*`) to the live resolution and matches within normalized ROIs with color/brightness sanity checks.
- **Visual State Checks**:
  - `is_darkened_overlay()`: Detects darkened MK Mobile error/popup overlays.
  - `is_defeat_banner()`: Checks red/yellow HSV ratio on the win/defeat banner.
  - `is_region_greyed_out()` / `is_mystery_pack_greyed_out()`: Checks saturation to tell if a button/pack/ad is disabled.
  - `is_featureless()`: Rejects flat/blank crops before saving learned templates.
  - `screens_differ()`: Downscaled mean pixel diff to confirm a tap had an effect.
  - `find_tower_markers()` / `tower_number_at()` / `has_green_hue()`: Locates quest towers and checks whether they are ongoing (green) or ready to claim.
- **OpenRouter**:
  - `_openrouter_vision_call()` / `ask_openrouter()` / `ask_ad_cooldown_seconds()` / `ask_pack_cooldown_seconds()`: Encodes screenshot to 960px JPEG, checks/sets shared `.openrouter_cooldown`, and returns `rate_limited` on HTTP `429`.

### 3. Guard, Safe Actions & Shared Sub-Loops (`mk_bot/bot.py`)
- **`_guard_screen(screen, focus)`**: Global interrupt pass run before every tick:
  1. External app (`Play Store` / `Chrome`) -> `go_back`
  2. Launcher -> `ensure_game_foreground()`
  3. `_handle_daily_login_bonus()` -> picks 1 of 8 cards if `Test Your Luck` is visible (retries if still visible)
  4. `_apply_claim_rules(..., before_darkened)` -> taps `retry_connection`
  5. `is_darkened_overlay()` -> checks `learned/error.json`
  6. `_apply_claim_rules(..., after_darkened)` -> taps `add_to_kollection`, `skip_all`, `fuse`, `popup_close_x`
- **`_safe_action()` -> `safe_press()` / `safe_tap_norm()` / `safe_swipe_norm()`**:
  1. `focus = get_current_focus()` -> `check = screencap()`
  2. If `_guard_screen(check, focus)` handles an interrupt -> defer action (`return False`)
  3. Execute press/tap/swipe
  4. If `verify=True` and screen didn't change (`not screens_differ`) and not guarded -> retry once
  5. If `expect` is set -> call `_wait_for_expected_screen(expect)`
- **`detect_screen()` / `_find_nav_path()` / `navigate(target, screen)`**: Identifies the current menu from `mk_bot/templates/screens/` via `game_map.json`, finds the shortest BFS path to `target`, and takes the next hop with `safe_press(..., expect=next_screen)`.
- **`_wait_for_expected_screen(expect, timeout=20s)`**: Loops `focus -> screencap -> check expected template -> _guard_screen -> _check_learned`; stops cleanly after `20s` if not reached (no OpenRouter).
- **`_check_learned()` / `_learn_from_vision()` / `_prune_learned()`**: Syncs `learned/*.json`, matches local templates first, executes `tap` or `back`, auto-prunes after 2 ineffective hits, and saves new screens as `<bucket>-<N>.png` + `<bucket>-<N>_full.png`.
- **`_ask_vision()` -> `_handle_vision_action()` + `_handle_openrouter_rate_limit()`**: Single OpenRouter entry point, used **only** for ads (`_watch_single_ad` / `step_ad`) and stuck unknown screens after Back fails (`_try_back_to_home`). Learns on screen change, or switches task on HTTP `429`.
- **`_claim_rewards_loop()`**: Loops `_guard_screen()` + `_check_learned()` until no more reward/claim popups remain.
- **`_wait_for_home_after_restart(timeout=60s)`**: Waits up to `60s` for `home_quest` while clearing startup popups, daily login, and claims (presses `back_button` if stuck after `35s`, no OpenRouter).
- **`_step_autobattle_fight(can_fight, soul_fallback)`**: Shared fight handler: `win continue (x2)` (or `defeat -> alert + IDLE`) -> `enable >> auto (x2)` -> `wait during auto` -> `recharge` (ad first, then 3-soul fallback if `soul_fallback=True`) -> `tap FIGHT` (when `can_fight=True`).
- **`_watch_single_ad()`**: Presses ad trigger -> waits up to `20s` for screen to leave ad button (restarts game ONLY if stuck `>20s` on ad button) -> waits `40s` -> loops local `learned` then OpenRouter until back on original in-game screen.

---

## Part 2: Big Feature Loops (Pseudocode)

### Startup & Master Loop (`InstanceLauncher` -> `BotHUD` -> `MKBot.run`)
```text
if launched without --serial:
    InstanceLauncher scans discover_mumu_instances()
    user clicks an instance -> spawns BotHUD(--serial)

MKBot.run() loop while not stopped:
    if paused or IDLE: wait and continue
    mode_job = {
        MAIN_MODE: "main",
        DAILY_MODE: "daily",
        QUEST_MODE: "quest",
        AD_MODE: "ad",
        BATTLE_MODE: "battle",
        LOOP_FIGHT_MODE: "loop_fight",
        CHECK_TIMERS_MODE: "check_timers",
    }[mode]

    LoopJob.run():
        focus = get_current_focus()
        frame = screencap()
        if _guard_screen(frame, focus): return
        result = handler(observation)
        if result is LoopHandoff(next_job):
            refresh frame if device acted -> run next_job
        if unknown_count >= 2 (for recover_unknown jobs):
            _try_back_to_home() (back up to 5x -> OpenRouter)
```

### `MAIN_MODE` (`step_main`)
```text
step_main(observation):
    if main_tasks.packs and pack_cooldown_remaining() <= 0:
        handoff -> step_packs
    if main_tasks.quests:
        handoff -> step_quest
    if auto_ads and ad_cooldown_remaining() <= 0:
        _return_to_main = True
        switch mode -> AD_MODE
    _wait_with_screen_checks(15s)
```

### `DAILY_MODE` (`step_daily`)
```text
step_daily(observation):
    if daily_tasks.battle.enabled and remaining > 0:
        handoff -> step_battle
    if daily_tasks.quick_battle.enabled and remaining > 0:
        handoff -> step_quick_battle
    switch mode -> MAIN_MODE
```

### `QUEST_MODE` (`step_quest`)
```text
step_quest(observation):
    if home_quest:      safe_press("home_quest", expect="quest_map")
    elif quest_repeat:  safe_press("quest_repeat"); bump quests_claimed; _wait_while_loading()
    elif quest_claim:   safe_press("quest_claim"); wait up to 10s for quest_repeat -> repeat or back
    elif quest_map:
        scan tower markers -> tap first non-green (ready) tower
        if none ready:
            if MAIN_MODE and packs due: return (next tick runs packs)
            if auto_ads due: switch mode -> AD_MODE
            _wait_with_screen_checks(30-60s, expected="quest_map")
    elif on ads/store:  safe_press("home_button", expect="home_quest")
    else:               _check_learned() or wait
```

### `PACKS` (`step_packs`)
```text
step_packs(observation):
    if pack_dice or pack_open_free:
        safe_press("pack_open_free"); _claim_rewards_loop(8); decrement remaining
    elif free_rewards_store:
        if free_packs_tab active:
            if daily pack not greyed:  safe_press("daily_pack_free", expect=pack_dice/open)
            elif bronze pack not greyed: safe_press("bronze_pack_free", expect=pack_dice/open)
            else: ask_pack_cooldown_seconds() -> save timers -> safe_press("home_button", expect="home_quest")
        else:
            safe_press("free_packs_tab", expect="daily/free_packs_tab")
    elif home_quest:    _tap_free_rewards_banner()
    elif quest_map:     safe_press("home_button", expect="home_quest")
    else:               _check_learned() or wait
```

### `AD_MODE` (`step_ad` + `_watch_single_ad`)
```text
step_ad(observation):
    if ad_watch_screen and mystery_pack greyed out:
        ask_ad_cooldown_seconds() -> save timer -> safe_press("home_button", expect="home_quest") -> MAIN/QUEST
    elif ad_watch_btn:
        _watch_single_ad("ad_watch_btn", return_to_game=False):
            press trigger -> wait up to 20s to leave button (if >20s stuck on button: restart_game())
            wait 40s for ad to play
            loop until _ad_returned_to_game():
                if _guard_screen(): continue
                if _check_learned(ad, error, game): re-check in 3s
                elif ad_llm_calls < 12: ask_openrouter() (if 429 -> pause ads & switch task)
                else: try Back -> top-right X -> exit watch
    elif ad_watch_screen (no WATCH AD 2x):
        read cooldown -> safe_press("home_button", expect="home_quest") -> MAIN/QUEST
    elif free_rewards_store:  tap EARN FREE or swipe right-to-left
    elif home_quest:          _tap_free_rewards_banner()
    else:                     _check_learned() -> if >=12 LLM calls: Back -> X -> pause 3m & switch task
```

### `BATTLE_MODE` (`step_battle`) & `QUICK_BATTLE` (`step_quick_battle`)
```text
step_battle(observation):
    if _step_autobattle_fight(can_fight=True) handled: mark in_battle_tower; return
    elif presets_header:    safe_press("go_back")
    elif battle_map:
        if returning from tower: increment battle_towers_done / decrement daily battle
        if target reached: safe_press("home_button", expect="home_quest") -> QUEST_MODE (if BATTLE_MODE)
        else: safe_press("battle_tower_1")
    elif home_battle:       safe_press("home_battle", expect="battle/battle_map")

step_quick_battle(observation):
    if qb_fight screen and battle_fight_btn enabled:
        tap FIGHT -> _wait_while_loading()
    if _step_autobattle_fight(can_fight=False, soul_fallback=True) handled:
        # win -> decrement qb remaining; auto; or ad recharge -> fallback to 3 souls
        return
    elif qb_menu:
        if remaining <= 0: safe_press("home_button", expect="home_quest")
        else: safe_press("qb_1_battle", expect=fight/recharge)
    elif realm_klash:       safe_press("qb_quick_battle", expect="qb/quick_battle_menu")
    elif home_quest:        safe_press("home_realm_klash", expect="qb/realm_klash_screen")
```

### `LOOP_FIGHT_MODE` (`step_loop_fight`)
```text
step_loop_fight(observation):
    if game not in foreground: ensure_game_foreground(); return
    if _step_autobattle_fight(can_fight=True) handled:
        miss_streak = 0; return
    if _check_learned(error, game):
        miss_streak = 0; return
    miss_streak += 1
    if miss_streak >= 3:
        _play_alert()
        switch mode -> IDLE
```

### `CHECK_TIMERS_MODE` (`step_check_timers`)
```text
step_check_timers(observation):
    if both packs and ads checked:
        safe_press("home_button", expect="home_quest") -> switch mode -> MAIN_MODE
    elif not checked_packs:
        go Home -> Free Rewards -> Free Packs tab -> read pack timers -> tap Free Rewards tab
    else:
        open Earn Free -> read ad cooldown (or 0 if ready) -> return Home
```

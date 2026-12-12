import base64
import json
import os
import tkinter as tk

import cv2

try:
    from vision import LEARNED_DIR, clear_template_cache, crop_norm
except ImportError:
    from mk_bot.vision import LEARNED_DIR, clear_template_cache, crop_norm


class LearnedEditor:
    BG = "#121110"
    PANEL = "#1C1A17"
    BTN = "#25221E"
    BTN_HOVER = "#302B24"
    BORDER = "#332D24"
    GOLD = "#D4A84B"
    GREEN = "#5FA874"
    CRIMSON = "#C94B4B"
    TEXT = "#EAE3D5"
    MUTED = "#9A9080"

    FULL_W = 640
    FULL_H = 360
    CROP_W = 220
    CROP_H = 150

    def __init__(self, parent, on_change=None):
        self.on_change = on_change
        self.win = tk.Toplevel(parent)
        self.win.title("MK Mobile Bot — Learned Screens Editor")
        self.win.geometry("980x620")
        self.win.minsize(900, 560)
        self.win.configure(bg=self.BG)

        self.bucket = "ad"
        self.data = {}
        self.keys = []
        self.selected_key = None

        self._full_bgr = None
        self._crop_bgr = None
        self._full_photo = None
        self._crop_photo = None
        self._disp_box = (0, 0, self.FULL_W, self.FULL_H)
        self._drag_start = None
        self._new_crop_norm = None
        self._roi = [0.0, 0.0, 1.0, 1.0]
        self._tap = (0.5, 0.5)
        self.action_var = tk.StringVar(value="tap")
        self.coords_var = tk.StringVar(value="Select an entry on the left")
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self.select_bucket("ad")

    @staticmethod
    def _bgr_to_photo(img, max_w, max_h):
        h, w = img.shape[:2]
        scale = min(max_w / max(1, w), max_h / max(1, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        ok, buf = cv2.imencode(".png", resized)
        if not ok:
            return None, nw, nh
        photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
        return photo, nw, nh

    def _build_ui(self):
        body = tk.Frame(self.win, bg=self.BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # Left sidebar
        side = tk.Frame(
            body, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, width=220
        )
        side.pack(side="left", fill="y", padx=(0, 10))
        side.pack_propagate(False)

        b_row = tk.Frame(side, bg=self.PANEL)
        b_row.pack(fill="x", padx=8, pady=(8, 6))
        self.bucket_btns = {}
        for b in ("ad", "error", "game"):
            btn = tk.Button(
                b_row,
                text=b.upper(),
                command=lambda bk=b: self.select_bucket(bk),
                bg=self.BTN,
                fg=self.TEXT,
                activebackground=self.BTN_HOVER,
                activeforeground=self.GOLD,
                relief="flat",
                bd=0,
                font=("Segoe UI", 9, "bold"),
                padx=8,
                pady=4,
                cursor="hand2",
            )
            btn.pack(side="left", expand=True, fill="x", padx=2)
            self.bucket_btns[b] = btn

        list_wrap = tk.Frame(side, bg=self.PANEL)
        list_wrap.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        scroll = tk.Scrollbar(list_wrap)
        scroll.pack(side="right", fill="y")
        self.listbox = tk.Listbox(
            list_wrap,
            bg="#141311",
            fg=self.TEXT,
            selectbackground=self.GOLD,
            selectforeground="#121110",
            highlightthickness=0,
            bd=0,
            font=("Consolas", 9),
            yscrollcommand=scroll.set,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.listbox.yview)
        self.listbox.bind("<<ListboxSelect>>", self._on_select_entry)

        tk.Button(
            side,
            text="↻ Reload",
            command=lambda: self.select_bucket(self.bucket),
            bg=self.BTN,
            fg=self.TEXT,
            activebackground=self.BTN_HOVER,
            activeforeground=self.GOLD,
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            pady=5,
            cursor="hand2",
        ).pack(fill="x", padx=8, pady=(0, 8))

        # Right editor area
        right = tk.Frame(body, bg=self.BG)
        right.pack(side="left", fill="both", expand=True)

        full_panel = tk.Frame(
            right, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1
        )
        full_panel.pack(fill="x", pady=(0, 8))
        tk.Label(
            full_panel,
            text="Full Screenshot  (Gold = Scan ROI, Cyan = New Crop, Red = Tap Point)",
            fg=self.MUTED,
            bg=self.PANEL,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=10, pady=(6, 4))

        self.full_canvas = tk.Canvas(
            full_panel,
            width=self.FULL_W,
            height=self.FULL_H,
            bg="#0D0C0B",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.full_canvas.pack(padx=10, pady=(0, 8))
        self.full_canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.full_canvas.bind("<B1-Motion>", self._on_drag_move)
        self.full_canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.full_canvas.bind("<ButtonPress-3>", self._on_right_click)

        bottom = tk.Frame(
            right, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1
        )
        bottom.pack(fill="both", expand=True)

        crop_col = tk.Frame(bottom, bg=self.PANEL)
        crop_col.pack(side="left", padx=10, pady=8)
        tk.Label(
            crop_col,
            text="Cropped Scan Template",
            fg=self.MUTED,
            bg=self.PANEL,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 4))
        self.crop_canvas = tk.Canvas(
            crop_col,
            width=self.CROP_W,
            height=self.CROP_H,
            bg="#0D0C0B",
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        self.crop_canvas.pack()

        ctrl_col = tk.Frame(bottom, bg=self.PANEL)
        ctrl_col.pack(side="left", fill="both", expand=True, padx=(4, 12), pady=10)

        tk.Label(
            ctrl_col,
            text="Left-drag on full image: set scan crop & tap center  |  Right-click: move tap point",
            fg=self.GOLD,
            bg=self.PANEL,
            font=("Segoe UI", 8),
            wraplength=430,
            justify="left",
        ).pack(anchor="w", pady=(0, 8))

        act_row = tk.Frame(ctrl_col, bg=self.PANEL)
        act_row.pack(anchor="w", pady=(0, 6))
        tk.Label(act_row, text="Action:", fg=self.MUTED, bg=self.PANEL, font=("Segoe UI", 9)).pack(
            side="left", padx=(0, 8)
        )
        for act in ("tap", "back"):
            tk.Radiobutton(
                act_row,
                text=act.upper(),
                value=act,
                variable=self.action_var,
                command=self._redraw_full_overlay,
                fg=self.TEXT,
                bg=self.PANEL,
                selectcolor=self.BG,
                activebackground=self.PANEL,
                activeforeground=self.GOLD,
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left", padx=(0, 10))

        tk.Label(
            ctrl_col,
            textvariable=self.coords_var,
            fg=self.TEXT,
            bg="#141311",
            font=("Consolas", 9),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill="x", pady=(0, 10))

        btn_row = tk.Frame(ctrl_col, bg=self.PANEL)
        btn_row.pack(fill="x")
        tk.Button(
            btn_row,
            text="Save Changes",
            command=self.save_current,
            bg=self.GREEN,
            fg="#121110",
            activebackground="#72BA87",
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left")
        tk.Button(
            btn_row,
            text="Delete Entry",
            command=self.delete_current,
            bg=self.CRIMSON,
            fg=self.TEXT,
            activebackground="#D86060",
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left", padx=(8, 0))

        tk.Label(
            ctrl_col,
            textvariable=self.status_var,
            fg=self.MUTED,
            bg=self.PANEL,
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x", pady=(10, 0))

    def _json_path(self):
        return os.path.join(LEARNED_DIR, f"{self.bucket}.json")

    def select_bucket(self, bucket):
        self.bucket = bucket
        for b, btn in self.bucket_btns.items():
            btn.config(
                bg=self.GOLD if b == bucket else self.BTN,
                fg="#121110" if b == bucket else self.TEXT,
            )
        try:
            with open(self._json_path(), "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.data = dict(raw) if isinstance(raw, dict) else {}
        except Exception:
            self.data = {}

        self.keys = list(self.data.keys())
        self.listbox.delete(0, tk.END)
        for k in self.keys:
            act = self.data[k].get("action", "tap")
            self.listbox.insert(tk.END, f"{k}  [{act}]")

        self.selected_key = None
        self._new_crop_norm = None
        if self.keys:
            self.listbox.selection_set(0)
            self._load_entry(self.keys[0])
        else:
            self._clear_preview()
            self.status_var.set(f"No entries in {bucket}.json")

    def _clear_preview(self):
        self._full_bgr = None
        self._crop_bgr = None
        self._full_photo = None
        self._crop_photo = None
        self.full_canvas.delete("all")
        self.crop_canvas.delete("all")
        self.coords_var.set("No entry selected")

    def _on_select_entry(self, _event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self.keys):
            self._load_entry(self.keys[idx])

    def _load_entry(self, key):
        self.selected_key = key
        self._new_crop_norm = None
        meta = self.data[key]
        self._roi = list(meta.get("roi", [0.0, 0.0, 1.0, 1.0]))
        self._tap = (float(meta.get("x", 0.5)), float(meta.get("y", 0.5)))
        self.action_var.set(meta.get("action", "tap"))

        full_path = os.path.join(LEARNED_DIR, self.bucket, f"{key}_full.png")
        crop_path = os.path.join(LEARNED_DIR, self.bucket, f"{key}.png")
        self._full_bgr = cv2.imread(full_path) if os.path.isfile(full_path) else None
        self._crop_bgr = cv2.imread(crop_path) if os.path.isfile(crop_path) else None

        self._render_full()
        self._render_crop()
        self._update_coords_label()
        self.status_var.set(f"Loaded {self.bucket}/{key}")

    def _render_full(self):
        self.full_canvas.delete("all")
        if self._full_bgr is None:
            self._full_photo = None
            self.full_canvas.create_text(
                self.FULL_W // 2,
                self.FULL_H // 2,
                text="No full screenshot (_full.png) saved for this entry",
                fill=self.MUTED,
                font=("Segoe UI", 10),
            )
            return
        photo, nw, nh = self._bgr_to_photo(self._full_bgr, self.FULL_W, self.FULL_H)
        self._full_photo = photo
        ox = (self.FULL_W - nw) // 2
        oy = (self.FULL_H - nh) // 2
        self._disp_box = (ox, oy, nw, nh)
        if photo is not None:
            self.full_canvas.create_image(ox, oy, anchor="nw", image=photo)
        self._redraw_full_overlay()

    def _redraw_full_overlay(self):
        self.full_canvas.delete("overlay")
        if self._full_bgr is None:
            return
        ox, oy, nw, nh = self._disp_box
        rx1, ry1, rx2, ry2 = self._roi
        self.full_canvas.create_rectangle(
            ox + rx1 * nw,
            oy + ry1 * nh,
            ox + rx2 * nw,
            oy + ry2 * nh,
            outline=self.GOLD,
            width=2,
            tags="overlay",
        )
        if self._new_crop_norm is not None:
            cx1, cy1, cx2, cy2 = self._new_crop_norm
            self.full_canvas.create_rectangle(
                ox + cx1 * nw,
                oy + cy1 * nh,
                ox + cx2 * nw,
                oy + cy2 * nh,
                outline="#4DD0E1",
                width=2,
                dash=(4, 2),
                tags="overlay",
            )
        if self.action_var.get() == "tap":
            tx = ox + self._tap[0] * nw
            ty = oy + self._tap[1] * nh
            self.full_canvas.create_oval(
                tx - 7, ty - 7, tx + 7, ty + 7, outline=self.CRIMSON, width=2, tags="overlay"
            )
            self.full_canvas.create_line(
                tx - 11, ty, tx + 11, ty, fill=self.CRIMSON, width=2, tags="overlay"
            )
            self.full_canvas.create_line(
                tx, ty - 11, tx, ty + 11, fill=self.CRIMSON, width=2, tags="overlay"
            )
        self._update_coords_label()

    def _render_crop(self):
        self.crop_canvas.delete("all")
        if self._crop_bgr is None or self._crop_bgr.size == 0:
            self._crop_photo = None
            self.crop_canvas.create_text(
                self.CROP_W // 2,
                self.CROP_H // 2,
                text="Missing crop",
                fill=self.MUTED,
                font=("Segoe UI", 9),
            )
            return
        photo, nw, nh = self._bgr_to_photo(self._crop_bgr, self.CROP_W - 8, self.CROP_H - 8)
        self._crop_photo = photo
        if photo is not None:
            self.crop_canvas.create_image(
                self.CROP_W // 2, self.CROP_H // 2, anchor="center", image=photo
            )

    def _canvas_to_norm(self, cx, cy):
        ox, oy, nw, nh = self._disp_box
        nx = max(0.0, min(1.0, (cx - ox) / max(1, nw)))
        ny = max(0.0, min(1.0, (cy - oy) / max(1, nh)))
        return nx, ny

    def _on_drag_start(self, event):
        if self._full_bgr is None or self.selected_key is None:
            return
        self._drag_start = self._canvas_to_norm(event.x, event.y)

    def _on_drag_move(self, event):
        if self._drag_start is None or self._full_bgr is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = self._canvas_to_norm(event.x, event.y)
        self._new_crop_norm = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self._redraw_full_overlay()

    def _on_drag_end(self, event):
        if self._drag_start is None or self._full_bgr is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = self._canvas_to_norm(event.x, event.y)
        self._drag_start = None
        nx1, ny1, nx2, ny2 = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
        if (nx2 - nx1) < 0.015 or (ny2 - ny1) < 0.015:
            return
        self._new_crop_norm = (nx1, ny1, nx2, ny2)
        pad = 0.04 if self.bucket == "ad" else 0.06
        self._roi = [
            max(0.0, round(nx1 - pad, 4)),
            max(0.0, round(ny1 - pad, 4)),
            min(1.0, round(nx2 + pad, 4)),
            min(1.0, round(ny2 + pad, 4)),
        ]
        self._tap = (round((nx1 + nx2) / 2.0, 4), round((ny1 + ny2) / 2.0, 4))
        self._crop_bgr = crop_norm(self._full_bgr, self._new_crop_norm)
        self._render_crop()
        self._redraw_full_overlay()
        self.status_var.set("Updated crop & tap preview (click Save Changes to apply)")

    def _on_right_click(self, event):
        if self._full_bgr is None or self.selected_key is None:
            return
        nx, ny = self._canvas_to_norm(event.x, event.y)
        self._tap = (round(nx, 4), round(ny, 4))
        self.action_var.set("tap")
        self._redraw_full_overlay()
        self.status_var.set("Updated tap point (click Save Changes to apply)")

    def _update_coords_label(self):
        rx1, ry1, rx2, ry2 = [round(v, 3) for v in self._roi]
        if self.action_var.get() == "tap":
            self.coords_var.set(
                f"Tap: ({self._tap[0]:.3f}, {self._tap[1]:.3f})   ROI: [{rx1}, {ry1}, {rx2}, {ry2}]"
            )
        else:
            self.coords_var.set(f"Action: BACK   ROI: [{rx1}, {ry1}, {rx2}, {ry2}]")

    def save_current(self):
        if not self.selected_key:
            return
        key = self.selected_key
        if self._new_crop_norm is not None and self._full_bgr is not None:
            cropped = crop_norm(self._full_bgr, self._new_crop_norm)
            if cropped.size > 0:
                fh, fw = self._full_bgr.shape[:2]
                if (fw, fh) != (1920, 1080):
                    nw = max(1, int(round(cropped.shape[1] * 1920.0 / fw)))
                    nh = max(1, int(round(cropped.shape[0] * 1080.0 / fh)))
                    cropped = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_CUBIC)
                out_dir = os.path.join(LEARNED_DIR, self.bucket)
                os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, f"{key}.png"), cropped)
                self._crop_bgr = cropped
                self._render_crop()
            self._new_crop_norm = None

        action = self.action_var.get()
        entry = {
            "template": f"{self.bucket}/{key}.png",
            "roi": [round(float(v), 4) for v in self._roi],
            "action": action,
        }
        if action == "tap":
            entry["x"] = round(float(self._tap[0]), 4)
            entry["y"] = round(float(self._tap[1]), 4)
        self.data[key] = entry
        with open(self._json_path(), "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
            f.write("\n")
        clear_template_cache()
        if self.on_change is not None:
            self.on_change()
        idx = self.keys.index(key)
        self.listbox.delete(idx)
        self.listbox.insert(idx, f"{key}  [{action}]")
        self.listbox.selection_set(idx)
        self._redraw_full_overlay()
        self.status_var.set(f"Saved {self.bucket}/{key} -> {self.bucket}.json")

    def delete_current(self):
        if not self.selected_key:
            return
        key = self.selected_key
        self.data.pop(key, None)
        with open(self._json_path(), "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
            f.write("\n")
        for fname in (f"{key}.png", f"{key}_full.png"):
            fpath = os.path.join(LEARNED_DIR, self.bucket, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass
        clear_template_cache()
        if self.on_change is not None:
            self.on_change()
        self.select_bucket(self.bucket)
        self.status_var.set(f"Deleted {self.bucket}/{key}")

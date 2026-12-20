"""GTK4 / libadwaita front end for SoundSlicer."""

from __future__ import annotations

import math
import os
import sys
import threading
from dataclasses import dataclass, field

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gst", "1.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gst, Gtk  # noqa: E402

import numpy as np  # noqa: E402

from . import core  # noqa: E402

APP_ID = "io.github.soundslicer"
# Icons shipped in the source tree, so the icon also shows when run uninstalled.
ICON_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "icons")

RED = (0.88, 0.20, 0.20)
ORANGE = (0.96, 0.55, 0.10)
BLUE = (0.21, 0.52, 0.89)
GREEN = (0.20, 0.75, 0.30)

# A marker is "start", "end" or ("split", index into Track.splits)
Marker = object


@dataclass
class Track:
    path: str
    info: core.AudioInfo | None = None
    samples: np.ndarray | None = None
    start: float = 0.0
    end: float = 0.0
    splits: list[float] = field(default_factory=list)
    excluded: set[int] = field(default_factory=set)  # part indices not written
    status: str = "loading…"
    error: str | None = None
    row: Gtk.Widget | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def duration(self) -> float:
        return self.info.duration if self.info else 0.0

    @property
    def ready(self) -> bool:
        return self.info is not None and self.samples is not None

    def marker_time(self, m) -> float:
        if m == "start":
            return self.start
        if m == "end":
            return self.end
        return self.splits[m[1]]

    def markers(self) -> list:
        return ["start"] + [("split", i) for i in range(len(self.splits))] + ["end"]

    def raw_parts(self) -> list[tuple[float, float]]:
        cuts = [self.start] + self.splits + [self.end]
        return list(zip(cuts, cuts[1:]))

    def add_split(self, t: float) -> int:
        """Insert a split, keeping part exclusions attached to the right audio."""
        i = sum(1 for s in self.splits if s < t)  # the part being split
        self.splits.insert(i, t)
        self.excluded = {p + 1 if p > i else p for p in self.excluded} | (
            {i + 1} if i in self.excluded else set())
        return i

    def remove_split(self, i: int):
        """Remove split i, merging parts i and i+1 (kept if either was kept)."""
        del self.splits[i]
        both_out = i in self.excluded and (i + 1) in self.excluded
        ex = set()
        for p in self.excluded:
            if p < i:
                ex.add(p)
            elif p > i + 1:
                ex.add(p - 1)
        if both_out:
            ex.add(i)
        self.excluded = ex

    def set_splits(self, splits: list[float]):
        self.splits = sorted(splits)
        self.excluded = set()


# ---------------------------------------------------------------- waveform

class Waveform(Gtk.DrawingArea):
    """Whole-file overview: waveform, trim markers, split markers, playhead."""

    HANDLE_PX = 8

    def __init__(self, win: "Window"):
        super().__init__()
        self.win = win
        self.set_hexpand(True)
        self.set_content_height(150)
        self.track: Track | None = None
        self.playhead: float | None = None
        self._drag = None
        self._drag_origin = 0.0
        self._peaks_cache: tuple[int, np.ndarray] | None = None
        self.set_draw_func(self._draw)

        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._drag_begin)
        drag.connect("drag-update", self._drag_update)
        drag.connect("drag-end", self._drag_end)
        self.add_controller(drag)
        click = Gtk.GestureClick(button=0)
        click.connect("pressed", self._pressed)
        self.add_controller(click)
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", self._motion)
        self.add_controller(motion)
        self.set_tooltip_text("Drag markers to move them · click to play from there · "
                              "double-click to add a split · right-click a split to remove it")

    def set_track(self, track: Track | None):
        self.track = track
        self._peaks_cache = None
        self.playhead = None
        self.queue_draw()

    def _x_to_t(self, x: float) -> float:
        w = max(1, self.get_width())
        return max(0.0, min(self.track.duration, x / w * self.track.duration))

    def _t_to_x(self, t: float) -> float:
        return t / (self.track.duration or 1) * self.get_width()

    def _hit(self, x: float):
        tr = self.track
        if not tr or not tr.ready:
            return None
        best, dist = None, self.HANDLE_PX + 1
        for m in tr.markers():
            d = abs(x - self._t_to_x(tr.marker_time(m)))
            if d < dist:
                best, dist = m, d
        return best

    def _motion(self, _c, x, _y):
        self.set_cursor_from_name("col-resize" if self._hit(x) else "default")

    def _pressed(self, gesture, n_press, x, _y):
        tr = self.track
        if not tr or not tr.ready:
            return
        button = gesture.get_current_button()
        hit = self._hit(x)
        if button == 3:
            if isinstance(hit, tuple):
                self.win.remove_split(hit[1])
            return
        if button == 1 and n_press == 2 and hit is None:
            self.win.add_split(self._x_to_t(x))

    def _drag_begin(self, gesture, x, _y):
        if not self.track or not self.track.ready or gesture.get_current_button() != 1:
            return
        self._drag = self._hit(x)
        self._drag_origin = x
        if self._drag is None:
            self.win.seek_play(self._x_to_t(x))
        else:
            self.win.select_marker(self._drag)

    def _drag_update(self, _g, dx, _dy):
        if self._drag is not None:
            self.win.move_marker(self._drag, self._x_to_t(self._drag_origin + dx))

    def _drag_end(self, *_):
        if self._drag is not None:
            self._drag = None
            self.win.markers_settled()

    def _draw(self, _area, cr, w, h):
        fg = self.get_color()
        cr.set_source_rgba(0, 0, 0, 0.18)
        cr.rectangle(0, 0, w, h)
        cr.fill()
        tr = self.track
        if not tr or not tr.ready:
            cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.5)
            cr.set_font_size(14)
            msg = (tr.error or tr.status) if tr else "Open or drop audio files to begin"
            ext = cr.text_extents(msg)
            cr.move_to(max(4, (w - ext.width) / 2), h / 2)
            cr.show_text(msg)
            return

        if not self._peaks_cache or self._peaks_cache[0] != w:
            p = core.envelope_peaks(tr.samples, w)
            with np.errstate(divide="ignore"):
                db = 20 * np.log10(np.maximum(p, 1e-6))
            self._peaks_cache = (w, np.clip((db + 60) / 60, 0, 1))  # dB scale: fades stay visible
        peaks = self._peaks_cache[1]

        parts = tr.raw_parts()
        part_x = [(self._t_to_x(a), self._t_to_x(b)) for a, b in parts]

        def part_of(x):
            for i, (a, b) in enumerate(part_x):
                if a <= x <= b:
                    return i
            return None

        mid = h / 2
        for x in range(w):
            a = peaks[x] * (mid - 4)
            p = part_of(x)
            if p is None:
                cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.25)
            elif p in tr.excluded:
                cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.4)
            else:
                cr.set_source_rgba(*BLUE, 0.95)
            cr.rectangle(x, mid - a, 1, max(1, 2 * a))
            cr.fill()

        # shade what will not be written
        sx, ex = part_x[0][0], part_x[-1][1]
        cr.set_source_rgba(0.75, 0.15, 0.15, 0.18)
        cr.rectangle(0, 0, sx, h)
        cr.rectangle(ex, 0, w - ex, h)
        for i in tr.excluded:
            if i < len(part_x):
                a, b = part_x[i]
                cr.rectangle(a, 0, b - a, h)
        cr.fill()

        # part numbers
        if len(parts) > 1:
            cr.set_font_size(11)
            for i, (a, b) in enumerate(part_x):
                label = f"{i + 1}" + (" (left out)" if i in tr.excluded else "")
                ext = cr.text_extents(label)
                if b - a > ext.width + 6:
                    cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.8)
                    cr.move_to((a + b - ext.width) / 2, h - 6)
                    cr.show_text(label)

        sel = self.win.selected
        for m in tr.markers():
            x = self._t_to_x(tr.marker_time(m))
            color = ORANGE if isinstance(m, tuple) else RED
            width = 3 if m == sel else 1.5
            cr.set_source_rgba(*color, 1)
            cr.rectangle(x - width / 2, 0, width, h)
            cr.fill()
            s = 8 if m == sel else 6
            cr.move_to(x - s, 0)
            cr.line_to(x + s, 0)
            cr.line_to(x, s + 3)
            cr.close_path()
            cr.fill()

        if self.playhead is not None:
            cr.set_source_rgba(*GREEN, 1)
            cr.rectangle(self._t_to_x(self.playhead) - 0.5, 0, 1.5, h)
            cr.fill()


# ---------------------------------------------------------------- detail view

class DetailView(Gtk.DrawingArea):
    """Zoomed level graph (dB) around the selected marker, for checking fades."""

    FLOOR_DB = -90.0

    def __init__(self, win: "Window"):
        super().__init__()
        self.win = win
        self.span = 4.0  # seconds either side of the marker
        self.set_hexpand(True)
        self.set_content_height(170)
        self.set_draw_func(self._draw)
        self._view: tuple[float, float] | None = None
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._drag_begin)
        drag.connect("drag-update", self._drag_update)
        drag.connect("drag-end", lambda *_: self.win.markers_settled())
        self.add_controller(drag)
        self._origin = 0.0

    def _x_to_t(self, x):
        a, b = self._view
        return a + x / max(1, self.get_width()) * (b - a)

    def _t_to_x(self, t):
        a, b = self._view
        return (t - a) / (b - a) * self.get_width()

    def _db_to_y(self, db, h):
        top, bottom = 14, h - 4
        f = (max(self.FLOOR_DB, min(0.0, db)) - 0) / self.FLOOR_DB
        return top + f * (bottom - top)

    def _drag_begin(self, _g, x, _y):
        self._origin = x

    def _drag_update(self, _g, dx, _dy):
        tr, m = self.win.current, self.win.selected
        if self._view and tr and tr.ready and m is not None:
            self.win.move_marker(m, self._x_to_t(self._origin + dx), keep_view=True)

    def _draw(self, _area, cr, w, h):
        fg = self.get_color()
        cr.set_source_rgba(0, 0, 0, 0.18)
        cr.rectangle(0, 0, w, h)
        cr.fill()
        tr, m = self.win.current, self.win.selected
        if not tr or not tr.ready or m is None:
            self._view = None
            cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.5)
            cr.set_font_size(13)
            msg = "Click a marker to inspect the cut up close"
            ext = cr.text_extents(msg)
            cr.move_to(max(4, (w - ext.width) / 2), h / 2)
            cr.show_text(msg)
            return
        t = tr.marker_time(m)
        if self._view is None or not self.win.keep_view or not (
                self._view[0] < t < self._view[1]):
            self._view = (t - self.span, t + self.span)
        a, b = self._view

        # dB grid
        cr.set_font_size(10)
        for db in (0, -20, -40, -60, -80):
            y = self._db_to_y(db, h)
            cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.12)
            cr.rectangle(0, y, w, 1)
            cr.fill()
            cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.45)
            cr.move_to(3, y - 2)
            cr.show_text(f"{db} dB")

        # time ticks every second
        cr.set_source_rgba(fg.red, fg.green, fg.blue, 0.12)
        for s in range(math.ceil(a), math.floor(b) + 1):
            cr.rectangle(self._t_to_x(s), 0, 1, h)
        cr.fill()

        # level curve (10 ms RMS)
        rate = core.ENVELOPE_RATE
        i0 = max(0, int(a * rate))
        seg = tr.samples[i0:max(i0, int(b * rate))]
        db = core.loudness_db(seg, 10.0, rate)
        if db.size:
            t0 = i0 / rate
            cr.move_to(self._t_to_x(t0), h)
            for k, v in enumerate(db):
                cr.line_to(self._t_to_x(t0 + (k + 0.5) * 0.01), self._db_to_y(v, h))
            cr.line_to(self._t_to_x(t0 + db.size * 0.01), h)
            cr.close_path()
            cr.set_source_rgba(*BLUE, 0.55)
            cr.fill()

        # thresholds
        for thr, color, label in ((self.win.thresh.get_value(), RED, "trim"),
                                  (self.win.split_thresh.get_value(), ORANGE, "split")):
            y = self._db_to_y(thr, h)
            cr.set_source_rgba(*color, 0.55)
            cr.set_dash([4, 4])
            cr.move_to(0, y)
            cr.line_to(w, y)
            cr.stroke()
            cr.set_dash([])
            cr.move_to(w - 40, y - 2)
            cr.show_text(label)

        # markers
        for mk in tr.markers():
            mt = tr.marker_time(mk)
            if not a <= mt <= b:
                continue
            x = self._t_to_x(mt)
            cr.set_source_rgba(*(ORANGE if isinstance(mk, tuple) else RED), 1)
            cr.rectangle(x - (1.5 if mk == m else 0.5), 0, 3 if mk == m else 1, h)
            cr.fill()
        if tr is self.win.current and self.win.wave.playhead is not None:
            ph = self.win.wave.playhead
            if a <= ph <= b:
                cr.set_source_rgba(*GREEN, 1)
                cr.rectangle(self._t_to_x(ph), 0, 1.5, h)
                cr.fill()


# ---------------------------------------------------------------- player

class Player:
    def __init__(self, on_tick, on_stop):
        Gst.init(None)
        self.pb = Gst.ElementFactory.make("playbin", "player")
        self.pb.set_property("video-sink", Gst.ElementFactory.make("fakesink", None))
        self.stop_at: float | None = None
        self.on_tick = on_tick
        self.on_stop = on_stop
        self._timer = None
        bus = self.pb.get_bus()
        bus.add_signal_watch()
        bus.connect("message::eos", lambda *a: self.stop())
        bus.connect("message::error", lambda *a: self.stop())

    @property
    def playing(self) -> bool:
        return self._timer is not None

    def play(self, path: str, start: float, end: float):
        self.stop()
        self.pb.set_property("uri", Gio.File.new_for_path(path).get_uri())
        self.pb.set_state(Gst.State.PAUSED)
        self.pb.get_state(2 * Gst.SECOND)
        self.pb.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
                            int(max(0, start) * Gst.SECOND))
        self.stop_at = end
        self.pb.set_state(Gst.State.PLAYING)
        self._timer = GLib.timeout_add(30, self._tick)

    def _tick(self):
        ok, pos = self.pb.query_position(Gst.Format.TIME)
        if ok:
            t = pos / Gst.SECOND
            self.on_tick(t)
            if self.stop_at is not None and t >= self.stop_at:
                self.stop()
                return False
        return True

    def stop(self):
        if self._timer is not None:
            GLib.source_remove(self._timer)
            self._timer = None
        self.pb.set_state(Gst.State.NULL)
        self.on_stop()


# ---------------------------------------------------------------- window

def spin(lo, hi, step, digits, value) -> Gtk.SpinButton:
    s = Gtk.SpinButton.new_with_range(lo, hi, step)
    s.set_digits(digits)
    s.set_value(value)
    s.set_valign(Gtk.Align.CENTER)
    return s


def row_with(title, widget, subtitle=None):
    r = Adw.ActionRow(title=title)
    if subtitle:
        r.set_subtitle(subtitle)
    r.add_suffix(widget)
    return r


def button(label=None, icon=None, tip=None, cb=None, css=None):
    b = Gtk.Button(valign=Gtk.Align.CENTER)
    if label:
        b.set_label(label)
    if icon:
        b.set_icon_name(icon)
    if tip:
        b.set_tooltip_text(tip)
    if cb:
        b.connect("clicked", lambda *_: cb())
    if css:
        b.add_css_class(css)
    return b


CUT_POSITIONS = [("middle", "Middle of the gap"),
                 ("start", "Right after the fade settles"),
                 ("end", "Just before the next sound")]


class Window(Adw.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="SoundSlicer")
        self.set_default_size(1180, 860)
        self.tracks: list[Track] = []
        self.current: Track | None = None
        self.selected = None  # selected marker of the current track
        self.keep_view = False
        self._updating = False
        self.out_folder = ""
        self.player = Player(self._on_tick, self._on_player_stop)

        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        header.pack_start(button(icon="document-open-symbolic", tip="Add files (Ctrl+O)",
                                 cb=self.open_dialog))
        header.pack_start(button(icon="folder-open-symbolic", tip="Add folder",
                                 cb=self.open_folder_dialog))
        header.pack_start(button(icon="edit-clear-all-symbolic", tip="Clear list", cb=self.clear))
        self.process_btn = button("Process All", cb=lambda: self.process(True), css="suggested-action")
        header.pack_end(self.process_btn)
        self.process_one_btn = button("Process Selected", cb=lambda: self.process(False))
        header.pack_end(self.process_one_btn)
        toolbar.add_top_bar(header)

        self.toasts = Adw.ToastOverlay()
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, position=300)
        self.toasts.set_child(paned)
        toolbar.set_content(self.toasts)
        self.set_content(toolbar)

        # --- file list
        self.listbox = Gtk.ListBox(selection_mode=Gtk.SelectionMode.SINGLE)
        self.listbox.add_css_class("navigation-sidebar")
        self.listbox.connect("row-selected", self._row_selected)
        placeholder = Gtk.Label(label="Drop audio files here", margin_top=24)
        placeholder.add_css_class("dim-label")
        self.listbox.set_placeholder(placeholder)
        paned.set_start_child(Gtk.ScrolledWindow(child=self.listbox,
                                                 hscrollbar_policy=Gtk.PolicyType.NEVER))
        paned.set_shrink_start_child(False)

        # --- editor
        ed = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10,
                     margin_top=12, margin_bottom=12, margin_start=12, margin_end=12)
        self.title_lbl = Gtk.Label(xalign=0, ellipsize=3)
        self.title_lbl.add_css_class("title-3")
        self.info_lbl = Gtk.Label(xalign=0)
        self.info_lbl.add_css_class("dim-label")
        ed.append(self.title_lbl)
        ed.append(self.info_lbl)

        self.wave = Waveform(self)
        ed.append(Gtk.Frame(child=self.wave))

        tb = Gtk.Box(spacing=6, halign=Gtk.Align.CENTER)
        self.btn_head = button("▶ Start", tip="Play the first 4 s after the start marker (Ctrl+1)",
                               cb=lambda: self.preview("head"))
        self.btn_all = button("▶ All kept", tip="Play everything that will be written (Space)",
                              cb=lambda: self.preview("all"))
        self.btn_tail = button("▶ End", tip="Play the last 4 s before the end marker (Ctrl+2)",
                               cb=lambda: self.preview("tail"))
        self.pos_lbl = Gtk.Label(width_chars=12)
        self.pos_lbl.add_css_class("monospace")
        for b in (self.btn_head, self.btn_all, self.btn_tail,
                  button(icon="media-playback-stop-symbolic", tip="Stop (Esc)", cb=self.player.stop),
                  self.pos_lbl):
            tb.append(b)
        ed.append(tb)

        # --- cut inspector
        insp = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        head = Gtk.Box(spacing=6)
        self.cut_lbl = Gtk.Label(xalign=0, hexpand=True, use_markup=True, wrap=True)
        head.append(self.cut_lbl)
        self.insp_buttons = [
            button(icon="go-previous-symbolic", tip="Previous marker ( [ )", cb=lambda: self.step_marker(-1)),
            button(icon="go-next-symbolic", tip="Next marker ( ] )", cb=lambda: self.step_marker(1)),
            button(icon="zoom-in-symbolic", tip="Zoom in", cb=lambda: self.zoom(0.5)),
            button(icon="zoom-out-symbolic", tip="Zoom out", cb=lambda: self.zoom(2)),
            button("▶ Up to cut", tip="Play the 3 s before the selected marker (Ctrl+3)",
                   cb=lambda: self.preview("before")),
            button("▶ From cut", tip="Play the 3 s after the selected marker (Ctrl+4)",
                   cb=lambda: self.preview("after")),
            button("Snap to quiet", tip="Move the marker to the quietest point within 1 s (S)",
                   cb=self.snap_selected),
        ]
        self.del_split_btn = button(icon="user-trash-symbolic", tip="Remove this split (Delete)",
                                    cb=lambda: self.remove_split(self.selected[1]))
        for b in self.insp_buttons + [self.del_split_btn]:
            head.append(b)
        insp.append(head)
        self.detail = DetailView(self)
        insp.append(Gtk.Frame(child=self.detail))
        ed.append(insp)

        # --- settings, row 1
        row1 = Gtk.Box(spacing=12, homogeneous=True)
        ed.append(row1)

        trim = Adw.PreferencesGroup(title="Trim")
        self.start_spin = spin(0, 1e6, 0.01, 3, 0)
        self.end_spin = spin(0, 1e6, 0.01, 3, 0)
        self.start_spin.connect("value-changed", self._spin_changed)
        self.end_spin.connect("value-changed", self._spin_changed)
        trim.add(row_with("Start (s)", self.start_spin))
        trim.add(row_with("End (s)", self.end_spin))
        self.removed_row = Adw.ActionRow(title="Removed", subtitle="—")
        self.removed_row.add_suffix(button("Reset", cb=self.reset_current))
        trim.add(self.removed_row)
        row1.append(trim)

        det = Adw.PreferencesGroup(title="Silence detection")
        self.thresh = spin(-90, -6, 1, 0, -48)
        self.keep_start = spin(0, 5000, 10, 0, 0)
        self.keep_end = spin(0, 5000, 10, 0, 0)
        self.follow_fades = Adw.SwitchRow(title="Follow fades", active=True,
                                          subtitle="Keep fade tails until they reach the noise floor")
        det.add(row_with("Threshold (dBFS)", self.thresh))
        det.add(row_with("Keep before sound (ms)", self.keep_start))
        det.add(row_with("Keep after sound (ms)", self.keep_end))
        det.add(self.follow_fades)
        self.thresh.connect("value-changed", lambda *_: self.detail.queue_draw())
        btns = Gtk.Box(spacing=6, halign=Gtk.Align.END, margin_top=6)
        btns.append(button("Detect", cb=lambda: self.detect(False)))
        btns.append(button("Detect All", cb=lambda: self.detect(True)))
        det.add(btns)
        row1.append(det)

        fx = Adw.PreferencesGroup(title="Processing", description="Any of these re-encodes lossy files")
        self.fade_in = spin(0, 30000, 50, 0, 0)
        self.fade_out = spin(0, 30000, 50, 0, 0)
        self.gain = spin(-40, 40, 0.5, 1, 0)
        fx.add(row_with("Fade in (ms)", self.fade_in))
        fx.add(row_with("Fade out (ms)", self.fade_out))
        fx.add(row_with("Gain (dB)", self.gain))
        self.norm_row = Adw.ExpanderRow(title="Normalize peak", show_enable_switch=True,
                                        enable_expansion=False)
        self.norm_target = spin(-30, 0, 0.1, 1, -1.0)
        self.norm_row.add_row(row_with("Target (dBFS)", self.norm_target))
        fx.add(self.norm_row)
        row1.append(fx)

        # --- settings, row 2: splitting
        row2 = Gtk.Box(spacing=12, homogeneous=True)
        ed.append(row2)
        sp = Adw.PreferencesGroup(
            title="Split points",
            description="Find the gaps between songs, or before a talk-over at the end")
        self.split_thresh = spin(-90, -10, 1, 0, -45)
        self.split_thresh.connect("value-changed", lambda *_: self.detail.queue_draw())
        self.min_gap = spin(0.1, 30, 0.1, 1, 1.0)
        self.cut_pos = Adw.ComboRow(title="Cut",
                                    model=Gtk.StringList.new([lbl for _k, lbl in CUT_POSITIONS]))
        self.trim_parts = Adw.SwitchRow(title="Trim silence in each part", active=True,
                                        subtitle="Uses the silence detection settings")
        self.trim_parts.connect("notify::active", lambda *_: self._refresh_parts())
        sp.add(row_with("Gap threshold (dBFS)", self.split_thresh))
        sp.add(row_with("Minimum gap (s)", self.min_gap))
        sp.add(self.cut_pos)
        sp.add(self.trim_parts)
        btns = Gtk.Box(spacing=6, halign=Gtk.Align.END, margin_top=6)
        btns.append(button("Clear", cb=self.clear_splits))
        btns.append(button("Find Splits", cb=lambda: self.find_splits(False)))
        btns.append(button("Find in All", cb=lambda: self.find_splits(True)))
        sp.add(btns)
        row2.append(sp)

        self.parts_group = Adw.PreferencesGroup(
            title="Parts", description="Untick a part to leave it out, e.g. a spoken outro")
        self._part_rows: list[Gtk.Widget] = []
        row2.append(self.parts_group)

        # --- output
        outg = Adw.PreferencesGroup(title="Output")
        self.out_mode = Adw.ComboRow(
            title="Save as",
            model=Gtk.StringList.new(["Add suffix", "Into folder", "Overwrite original"]),
            subtitle="Split files get “ - 01”, “ - 02”… added")
        self.out_mode.connect("notify::selected", lambda *_: self._sync_output_rows())
        outg.add(self.out_mode)
        self.suffix_row = Adw.EntryRow(title="Suffix", text="_trimmed")
        outg.add(self.suffix_row)
        self.folder_row = Adw.ActionRow(title="Folder", subtitle="(none)")
        self.folder_row.add_suffix(button("Choose…", cb=self.choose_output_folder))
        outg.add(self.folder_row)
        self.backup_row = Adw.SwitchRow(title="Keep .bak backup", active=True)
        outg.add(self.backup_row)
        self.reencode_row = Adw.SwitchRow(title="Always re-encode", active=False,
                                          subtitle="Off: lossy files are cut without quality loss")
        outg.add(self.reencode_row)
        ed.append(outg)
        self._sync_output_rows()

        paned.set_end_child(Gtk.ScrolledWindow(child=ed, hscrollbar_policy=Gtk.PolicyType.NEVER))

        drop = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop.connect("drop", self._on_drop)
        self.add_controller(drop)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._on_key)
        self.add_controller(keys)

        self._update_editor()

    # ---------------- files

    def _on_drop(self, _t, value, _x, _y):
        self.add_paths([f.get_path() for f in value.get_files() if f.get_path()])
        return True

    def open_dialog(self):
        dlg = Gtk.FileDialog(title="Add audio files")
        f = Gtk.FileFilter(name="Audio files")
        for ext in sorted(core.AUDIO_EXTENSIONS):
            f.add_suffix(ext[1:])
        f.add_mime_type("audio/*")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(f)
        dlg.set_filters(filters)

        def done(d, res):
            try:
                files = d.open_multiple_finish(res)
            except GLib.Error:
                return
            self.add_paths([files.get_item(i).get_path() for i in range(files.get_n_items())])
        dlg.open_multiple(self, None, done)

    def open_folder_dialog(self):
        def done(d, res):
            try:
                self.add_paths([d.select_folder_finish(res).get_path()])
            except GLib.Error:
                pass
        Gtk.FileDialog(title="Add folder").select_folder(self, None, done)

    def choose_output_folder(self):
        def done(d, res):
            try:
                self.out_folder = d.select_folder_finish(res).get_path()
            except GLib.Error:
                return
            self.folder_row.set_subtitle(self.out_folder)
        Gtk.FileDialog(title="Output folder").select_folder(self, None, done)

    def add_paths(self, paths):
        expanded = []
        for p in paths:
            if os.path.isdir(p):
                for root, _d, names in os.walk(p):
                    for n in sorted(names):
                        if os.path.splitext(n)[1].lower() in core.AUDIO_EXTENSIONS:
                            expanded.append(os.path.join(root, n))
            else:
                expanded.append(p)
        known = {t.path for t in self.tracks}
        new = []
        for p in expanded:
            p = os.path.abspath(p)
            if p not in known:
                known.add(p)
                new.append(Track(p))
        for t in new:
            self.tracks.append(t)
            t.row = self._make_row(t)
            self.listbox.append(t.row)
        if new and self.current is None:
            self.listbox.select_row(new[0].row)
        threading.Thread(target=self._load_worker, args=(new,), daemon=True).start()

    def _load_worker(self, tracks):
        det = self._detect_settings()
        for t in tracks:
            try:
                t.info = core.probe(t.path)
                t.samples = core.load_samples(t.path)
                t.end = t.info.duration
                b = core.detect_bounds(t.samples, det)
                if b:
                    t.start, t.end = b
                    t.status = "ready"
                else:
                    t.status = "all silent"
            except core.SliceError as e:
                t.error = str(e)
                t.status = "error"
            GLib.idle_add(self._track_updated, t)

    def clear(self):
        self.player.stop()
        self.tracks.clear()
        self.listbox.remove_all()
        self.current = None
        self.selected = None
        self.wave.set_track(None)
        self._update_editor()

    def _make_row(self, t: Track):
        row = Adw.ActionRow(title=GLib.markup_escape_text(t.name), subtitle=t.status)
        row.set_title_lines(1)
        row.set_subtitle_lines(2)
        rm = button(icon="list-remove-symbolic", tip="Remove from list",
                    cb=lambda: self.remove_track(t), css="flat")
        row.add_suffix(rm)
        row.track = t
        return row

    def remove_track(self, t: Track):
        if self.current is t:
            self.player.stop()
        self.tracks.remove(t)
        self.listbox.remove(t.row)
        if self.current is t:
            self.current = None
            self.selected = None
            self.wave.set_track(None)
            self._update_editor()

    def _row_subtitle(self, t: Track) -> str:
        if t.error:
            return "⚠ " + t.error
        if not t.info:
            return t.status
        bits = [core.fmt_time(t.duration), f"−{t.start:.2f}s / −{max(0.0, t.duration - t.end):.2f}s"]
        if t.splits:
            kept = len(t.splits) + 1 - len(t.excluded)
            bits.append(f"{kept} of {len(t.splits) + 1} parts")
        elif t.excluded:
            bits.append("excluded")
        bits.append(t.status)
        return " · ".join(bits)

    def _track_updated(self, t: Track):
        if t.row is not None:
            t.row.set_subtitle(GLib.markup_escape_text(self._row_subtitle(t)))
        if t is self.current:
            self.wave.set_track(t)
            self._update_editor()
        return False

    def _row_selected(self, _lb, row):
        self.player.stop()
        self.current = row.track if row else None
        self.selected = None
        self.wave.set_track(self.current)
        self._update_editor()

    # ---------------- markers

    def select_marker(self, m):
        self.selected = m
        self.keep_view = False
        self._redraw()
        self._update_cut_info()

    def step_marker(self, d: int):
        t = self.current
        if not t or not t.ready:
            return
        ms = t.markers()
        i = ms.index(self.selected) if self.selected in ms else (-1 if d > 0 else len(ms))
        self.select_marker(ms[max(0, min(len(ms) - 1, i + d))])

    def move_marker(self, m, time: float, keep_view: bool = False):
        """Move a marker, keeping marker order (start < splits < end)."""
        t = self.current
        ms = t.markers()
        i = ms.index(m)
        lo = t.marker_time(ms[i - 1]) + 0.01 if i > 0 else 0.0
        hi = t.marker_time(ms[i + 1]) - 0.01 if i < len(ms) - 1 else t.duration
        time = max(lo, min(hi, time))
        if m == "start":
            t.start = time
        elif m == "end":
            t.end = time
        else:
            t.splits[m[1]] = time
        self.selected = m
        self.keep_view = keep_view
        self._redraw()
        self._sync_spins()
        self._update_cut_info()

    def markers_settled(self):
        self.keep_view = False
        if self.current:
            self._track_updated(self.current)

    def nudge(self, seconds: float):
        if self.current and self.current.ready and self.selected is not None:
            self.move_marker(self.selected, self.current.marker_time(self.selected) + seconds,
                             keep_view=True)
            self.markers_settled()

    def add_split(self, time: float):
        t = self.current
        if not t or not t.ready or not (t.start < time < t.end):
            return
        time = core.snap_to_quiet(t.samples, time, radius=0.5)
        if not (t.start < time < t.end) or any(abs(time - s) < 0.05 for s in t.splits):
            return
        i = t.add_split(time)
        self.selected = ("split", i)
        self._track_updated(t)

    def remove_split(self, i: int):
        t = self.current
        if not t or i >= len(t.splits):
            return
        t.remove_split(i)
        self.selected = None
        self._track_updated(t)

    def snap_selected(self):
        t, m = self.current, self.selected
        if t and t.ready and m is not None:
            self.move_marker(m, core.snap_to_quiet(t.samples, t.marker_time(m), radius=1.0))
            self.markers_settled()

    def zoom(self, factor: float):
        self.detail.span = max(0.25, min(60.0, self.detail.span * factor))
        self.keep_view = False
        self.detail.queue_draw()

    def _redraw(self):
        self.wave.queue_draw()
        self.detail.queue_draw()

    def _update_cut_info(self):
        t, m = self.current, self.selected
        has = bool(t and t.ready and m is not None)
        for b in self.insp_buttons[4:]:
            b.set_sensitive(has)
        self.del_split_btn.set_visible(has and isinstance(m, tuple))
        if not has:
            self.cut_lbl.set_label("<b>Cut inspector</b> — click a marker to see the level "
                                   "around it in dB; drag in the graph to fine-tune")
            return
        time = t.marker_time(m)
        name = {"start": "Start", "end": "End"}.get(m) or f"Split {m[1] + 1}"
        # level on the side being thrown away (start/end) or straddling a split
        probe_t = time - 0.025 if m == "start" else time + 0.025 if m == "end" else time
        lvl = core.level_at(t.samples, probe_t, 50.0)
        lvl_s = "silence" if not math.isfinite(lvl) or lvl < -100 else f"{lvl:.0f} dB"
        before = core.level_at(t.samples, time - 0.1, 100.0)
        after = core.level_at(t.samples, time + 0.1, 100.0)
        audible = lambda v: math.isfinite(v) and v > core.INAUDIBLE_DB  # noqa: E731
        warn = None
        # A fade-out is clipped if it is still audible *after* the cut and dropping.
        if m != "start" and audible(after) and (not math.isfinite(before) or after < before - 1):
            warn = (f"fade-out still audible after the cut ({after:.0f} dB) — "
                    "its tail ends up on the other side")
        # A fade-in is clipped if it is already audible *before* the cut and rising.
        elif m != "end" and audible(before) and (not math.isfinite(after) or before < after - 1):
            warn = (f"fade-in already audible before the cut ({before:.0f} dB) — "
                    "its start ends up on the other side")
        elif math.isfinite(lvl) and lvl > -55:
            warn = "not quiet at the cut"
        verdict = (f"  <span foreground='#e5a50a'>⚠ {warn}</span>" if warn
                   else "  <span foreground='#2ec27e'>✓ quiet at the cut</span>")
        self.cut_lbl.set_label(f"<b>{name}</b> at {core.fmt_time(time)} · level {lvl_s}{verdict}")

    # ---------------- editor state

    def _sync_spins(self):
        t = self.current
        if not t or not t.ready:
            return
        self._updating = True
        self.start_spin.set_range(0, t.duration)
        self.end_spin.set_range(0, t.duration)
        self.start_spin.set_value(t.start)
        self.end_spin.set_value(t.end)
        self.removed_row.set_subtitle(
            f"{t.start:.3f} s from start, {max(0, t.duration - t.end):.3f} s from end")
        self._updating = False

    def _update_editor(self):
        t = self.current
        ready = bool(t and t.ready)
        for w in (self.start_spin, self.end_spin, self.btn_head, self.btn_all, self.btn_tail,
                  *self.insp_buttons[:4], self.process_one_btn):
            w.set_sensitive(ready)
        self.process_btn.set_sensitive(any(x.ready for x in self.tracks))
        if t:
            self.title_lbl.set_label(t.name)
            self.info_lbl.set_label(t.info.describe() + f" · {core.fmt_time(t.duration)}"
                                    if t.info else (t.error or t.status))
        else:
            self.title_lbl.set_label("No file selected")
            self.info_lbl.set_label("")
        if ready:
            if self.selected is not None and self.selected not in t.markers():
                self.selected = None
            self._sync_spins()
        else:
            self.selected = None
            self.removed_row.set_subtitle("—")
        self._update_cut_info()
        self._refresh_parts()
        self._redraw()

    def _refresh_parts(self):
        for r in self._part_rows:
            self.parts_group.remove(r)
        self._part_rows = []
        t = self.current
        if not t or not t.ready:
            return
        planned = {i: (a, b) for i, a, b in self._plan(t, include_excluded=True)}
        raw = t.raw_parts()
        if len(raw) == 1:
            lbl = Adw.ActionRow(title="No splits",
                                subtitle="Use Find Splits, or double-click the waveform to add one")
            self.parts_group.add(lbl)
            self._part_rows.append(lbl)
            return
        for i, (a, b) in enumerate(raw):
            if i in planned:
                pa, pb = planned[i]
                sub = f"{core.fmt_time(pa)} – {core.fmt_time(pb)}  ({pb - pa:.1f} s)"
            else:
                sub = "all silent — will be skipped"
            row = Adw.ActionRow(title=f"Part {i + 1}", subtitle=sub)
            chk = Gtk.CheckButton(active=i not in t.excluded, valign=Gtk.Align.CENTER)
            chk.connect("toggled", self._toggle_part, i)
            row.add_prefix(chk)
            row.set_activatable_widget(chk)
            row.add_suffix(button(icon="media-playback-start-symbolic", tip="Play this part",
                                  cb=lambda a=a, b=b: self._play(a, b), css="flat"))
            self.parts_group.add(row)
            self._part_rows.append(row)

    def _toggle_part(self, chk, i):
        t = self.current
        if chk.get_active():
            t.excluded.discard(i)
        else:
            t.excluded.add(i)
        if t.row is not None:
            t.row.set_subtitle(GLib.markup_escape_text(self._row_subtitle(t)))
        self._redraw()

    def _spin_changed(self, *_):
        if self._updating or not self.current or not self.current.ready:
            return
        t = self.current
        s, e = self.start_spin.get_value(), self.end_spin.get_value()
        first = t.splits[0] if t.splits else e
        last = t.splits[-1] if t.splits else s
        if not (s < first and last < e):
            self._sync_spins()
            return
        t.start, t.end = s, e
        self._track_updated(t)

    def reset_current(self):
        t = self.current
        if t and t.ready:
            t.start, t.end = 0.0, t.duration
            t.set_splits([])
            self.selected = None
            self._track_updated(t)

    def _detect_settings(self) -> core.DetectSettings:
        return core.DetectSettings(self.thresh.get_value(),
                                   keep_start_ms=self.keep_start.get_value(),
                                   keep_end_ms=self.keep_end.get_value(),
                                   follow_fades=self.follow_fades.get_active())

    def detect(self, all_tracks: bool):
        det = self._detect_settings()
        for t in (self.tracks if all_tracks else [self.current] if self.current else []):
            if not t.ready:
                continue
            b = core.detect_bounds(t.samples, det)
            if b:
                t.start, t.end = b
                t.status = "ready"
            else:
                t.start, t.end = 0.0, t.duration
                t.status = "all silent"
            t.splits = [s for s in t.splits if t.start < s < t.end]
            t.excluded = {i for i in t.excluded if i <= len(t.splits)}
            self._track_updated(t)

    def find_splits(self, all_tracks: bool):
        ss = core.SplitSettings(self.split_thresh.get_value(), self.min_gap.get_value(),
                                CUT_POSITIONS[self.cut_pos.get_selected()][0])
        found = 0
        for t in (self.tracks if all_tracks else [self.current] if self.current else []):
            if not t.ready:
                continue
            gaps = core.find_gaps(t.samples, ss, t.start, t.end)
            t.set_splits([g.split for g in gaps])
            found += len(gaps)
            self._track_updated(t)
        self.selected = ("split", 0) if self.current and self.current.splits else None
        self._update_editor()
        if not found:
            self.toasts.add_toast(Adw.Toast(
                title="No gaps found — try a higher gap threshold or a shorter minimum gap",
                timeout=5))

    def clear_splits(self):
        t = self.current
        if t:
            t.set_splits([])
            self.selected = None
            self._track_updated(t)

    def _plan(self, t: Track, include_excluded: bool = False):
        return core.plan_parts(
            t.samples, t.start, t.end, t.splits,
            excluded=frozenset() if include_excluded else frozenset(t.excluded),
            trim=self._detect_settings() if self.trim_parts.get_active() else None)

    def _sync_output_rows(self):
        m = self.out_mode.get_selected()
        self.suffix_row.set_visible(m == 0)
        self.folder_row.set_visible(m == 1)
        self.backup_row.set_visible(m == 2)

    # ---------------- playback

    def _play(self, a: float, b: float):
        if self.current and self.current.ready:
            self.player.play(self.current.path, max(0.0, a), min(self.current.duration, b))

    def preview(self, which: str):
        t = self.current
        if not t or not t.ready:
            return
        if which == "head":
            self._play(t.start, min(t.end, t.start + 4))
        elif which == "tail":
            self._play(max(t.start, t.end - 4), t.end)
        elif which == "all":
            self._play(t.start, t.end)
        elif self.selected is not None:
            c = t.marker_time(self.selected)
            if which == "before":
                self._play(c - 3, c)
            else:
                self._play(c, c + 3)

    def seek_play(self, time: float):
        t = self.current
        if t and t.ready:
            self._play(time, t.end if time < t.end else t.duration)

    def _on_tick(self, t: float):
        self.wave.playhead = t
        self._redraw()
        self.pos_lbl.set_label(core.fmt_time(t))

    def _on_player_stop(self):
        if hasattr(self, "detail"):
            self.wave.playhead = None
            self._redraw()
            self.pos_lbl.set_label("")

    def _on_key(self, _c, keyval, _code, state):
        ctrl = state & Gdk.ModifierType.CONTROL_MASK
        shift = state & Gdk.ModifierType.SHIFT_MASK
        focus = self.get_focus()
        typing = isinstance(focus, (Gtk.Text, Gtk.Entry, Gtk.SpinButton))
        if ctrl:
            actions = {Gdk.KEY_o: self.open_dialog,
                       Gdk.KEY_1: lambda: self.preview("head"),
                       Gdk.KEY_2: lambda: self.preview("tail"),
                       Gdk.KEY_3: lambda: self.preview("before"),
                       Gdk.KEY_4: lambda: self.preview("after")}
            if keyval in actions:
                actions[keyval]()
                return True
            return False
        if typing:
            return False
        step = 0.1 if shift else 0.01
        actions = {
            Gdk.KEY_space: lambda: self.player.stop() if self.player.playing else self.preview("all"),
            Gdk.KEY_Escape: self.player.stop,
            Gdk.KEY_bracketleft: lambda: self.step_marker(-1),
            Gdk.KEY_bracketright: lambda: self.step_marker(1),
            Gdk.KEY_comma: lambda: self.nudge(-step),
            Gdk.KEY_less: lambda: self.nudge(-step),
            Gdk.KEY_period: lambda: self.nudge(step),
            Gdk.KEY_greater: lambda: self.nudge(step),
            Gdk.KEY_s: self.snap_selected,
            Gdk.KEY_Delete: lambda: isinstance(self.selected, tuple)
            and self.remove_split(self.selected[1]),
        }
        if keyval in actions:
            actions[keyval]()
            return True
        return False

    # ---------------- processing

    def _output_settings(self) -> core.OutputSettings:
        mode = ["suffix", "folder", "overwrite"][self.out_mode.get_selected()]
        return core.OutputSettings(mode=mode, suffix=self.suffix_row.get_text() or "_trimmed",
                                   folder=self.out_folder, backup=self.backup_row.get_active(),
                                   force_reencode=self.reencode_row.get_active())

    def _template(self) -> core.Edit:
        return core.Edit(
            0, 0,
            fade_in=self.fade_in.get_value() / 1000,
            fade_out=self.fade_out.get_value() / 1000,
            gain_db=self.gain.get_value(),
            normalize_db=self.norm_target.get_value() if self.norm_row.get_enable_expansion() else None,
        )

    def process(self, all_tracks: bool):
        targets = [t for t in (self.tracks if all_tracks else [self.current]) if t and t.ready]
        if not targets:
            return
        out = self._output_settings()
        if out.mode == "folder" and not self.out_folder:
            self.toasts.add_toast(Adw.Toast(title="Choose an output folder first"))
            return
        jobs = [(t, self._plan(t)) for t in targets]
        if out.mode == "overwrite":
            if any(len(p) > 1 for _t, p in jobs):
                self.toasts.add_toast(Adw.Toast(
                    title="Split files can't overwrite the original — save with a suffix or into a folder",
                    timeout=6))
                return
            dlg = Adw.AlertDialog(
                heading="Overwrite original files?",
                body=f"{len(jobs)} file(s) will be replaced"
                     + (" (a .bak copy of each is kept)." if out.backup else ". This cannot be undone."))
            dlg.add_response("cancel", "Cancel")
            dlg.add_response("go", "Overwrite")
            dlg.set_response_appearance("go", Adw.ResponseAppearance.DESTRUCTIVE)
            dlg.connect("response", lambda _d, r: r == "go" and self._run(jobs, out))
            dlg.present(self)
            return
        self._run(jobs, out)

    def _run(self, jobs, out):
        self.player.stop()
        self.process_btn.set_sensitive(False)
        self.process_one_btn.set_sensitive(False)
        for t, _ in jobs:
            t.status = "queued"
            self._track_updated(t)
        threading.Thread(target=self._process_worker, args=(jobs, out, self._template()),
                         daemon=True).start()

    def _process_worker(self, jobs, out, template):
        ok = fail = files = 0
        for t, parts in jobs:
            t.status = "processing…"
            GLib.idle_add(self._track_updated, t)
            try:
                results = core.process_parts(t.info, parts, template, out)
                files += len(results)
                how = results[0].messages[0]
                t.status = (f"✓ {len(results)} files, {how}" if len(results) > 1
                            else "✓ " + ", ".join(results[0].messages))
                ok += 1
                if out.mode == "overwrite":
                    t.info = core.probe(t.path)
                    t.samples = core.load_samples(t.path)
                    t.start, t.end = 0.0, t.info.duration
                    t.set_splits([])
            except core.SliceError as e:
                t.status = "✗ " + str(e)
                fail += 1
            GLib.idle_add(self._track_updated, t)
        GLib.idle_add(self._done, ok, fail, files)

    def _done(self, ok, fail, files):
        msg = f"Wrote {files} file(s) from {ok} source(s)" + (f", {fail} failed" if fail else "")
        self.toasts.add_toast(Adw.Toast(title=msg, timeout=4))
        self.selected = None
        self.wave.set_track(self.current)
        self._update_editor()
        return False


class App(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.HANDLES_OPEN
                         | Gio.ApplicationFlags.NON_UNIQUE)
        self.win: Window | None = None

    def _window(self) -> Window:
        if self.win is None:
            self.win = Window(self)
        return self.win

    def do_startup(self):
        Adw.Application.do_startup(self)
        display = Gdk.Display.get_default()
        if display is not None and os.path.isdir(ICON_DIR):
            Gtk.IconTheme.get_for_display(display).add_search_path(ICON_DIR)
        Gtk.Window.set_default_icon_name(APP_ID)

    def do_activate(self):
        self._window().present()

    def do_open(self, files, _n, _hint):
        w = self._window()
        w.present()
        w.add_paths([f.get_path() for f in files if f.get_path()])


def main(argv=None) -> int:
    try:
        core.require_tools()
    except core.SliceError as e:
        print(e, file=sys.stderr)
        return 2
    GLib.set_prgname(APP_ID)  # window class matches the .desktop file's StartupWMClass
    GLib.set_application_name("SoundSlicer")
    return App().run(argv if argv is not None else sys.argv)


if __name__ == "__main__":
    sys.exit(main())

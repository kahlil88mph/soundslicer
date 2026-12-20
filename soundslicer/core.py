"""Core audio logic for SoundSlicer: probing, silence detection and trimming.

Everything goes through ffmpeg/ffprobe, so any format ffmpeg can read works.
When a job only trims (no fades, no gain), lossy files are stream-copied so
they are never re-encoded; lossless files (WAV, FLAC, ALAC, AIFF...) are
re-encoded with the same codec, which is bit-exact and sample-accurate.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

ENVELOPE_RATE = 8000  # Hz, mono analysis rate used for waveform + detection

AUDIO_EXTENSIONS = {
    ".mp3", ".mp2", ".wav", ".wave", ".flac", ".ogg", ".oga", ".opus",
    ".m4a", ".m4b", ".aac", ".mp4", ".wma", ".aif", ".aiff", ".aifc",
    ".ape", ".wv", ".mka", ".ac3",
}

LOSSLESS_CODECS = {"flac", "alac", "ape", "wavpack", "tta", "mlp", "truehd"}

# Encoders used when a lossy file has to be re-encoded (fades/gain).
LOSSY_ENCODERS = {
    "mp3": "libmp3lame",
    "mp2": "mp2",
    "vorbis": "libvorbis",
    "opus": "libopus",
    "aac": "aac",
    "wmav1": "wmav1",
    "wmav2": "wmav2",
    "ac3": "ac3",
}


class SliceError(Exception):
    pass


def _clean_err(stderr: str, path: str) -> str:
    """First meaningful ffmpeg error line, without '[mp3 @ 0x..]' and path noise."""
    for line in stderr.strip().splitlines():
        line = re.sub(r"^\[[^\]]*@ 0x[0-9a-f]+\]\s*", "", line).replace(path + ": ", "").strip()
        if line:
            return line
    return "unknown error"


def require_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise SliceError(f"Missing required tool(s): {', '.join(missing)}. Install ffmpeg.")


@dataclass
class AudioInfo:
    path: str
    duration: float
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None
    sample_fmt: str | None
    bits_per_raw_sample: int | None
    format_name: str
    has_cover: bool

    @property
    def lossless(self) -> bool:
        return self.codec in LOSSLESS_CODECS or self.codec.startswith("pcm_")

    def describe(self) -> str:
        parts = [self.codec.upper(), f"{self.sample_rate / 1000:g} kHz",
                 {1: "mono", 2: "stereo"}.get(self.channels, f"{self.channels} ch")]
        if self.bit_rate and not self.lossless:
            parts.append(f"{round(self.bit_rate / 1000)} kbps")
        return " · ".join(parts)


def probe(path: str) -> AudioInfo:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", path],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        raise SliceError(f"Cannot read file: {_clean_err(e.stderr, path)}") from e
    data = json.loads(out)
    streams = data.get("streams", [])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise SliceError(f"No audio stream in {os.path.basename(path)}")
    fmt = data.get("format", {})

    def num(v, cast=float):
        try:
            return cast(v)
        except (TypeError, ValueError):
            return None

    duration = num(audio.get("duration")) or num(fmt.get("duration")) or 0.0
    bit_rate = num(audio.get("bit_rate"), int) or num(fmt.get("bit_rate"), int)
    has_cover = any(s.get("codec_type") == "video" for s in streams)
    return AudioInfo(
        path=path,
        duration=duration,
        codec=audio.get("codec_name", "unknown"),
        sample_rate=num(audio.get("sample_rate"), int) or 44100,
        channels=num(audio.get("channels"), int) or 2,
        bit_rate=bit_rate,
        sample_fmt=audio.get("sample_fmt"),
        bits_per_raw_sample=num(audio.get("bits_per_raw_sample"), int),
        format_name=fmt.get("format_name", ""),
        has_cover=has_cover,
    )


def load_samples(path: str, rate: int = ENVELOPE_RATE) -> np.ndarray:
    """Decode the first audio stream to mono float32 at `rate` Hz.

    Uses the per-sample max of absolute channel values rather than a plain
    downmix, so out-of-phase stereo content is not mistaken for silence.
    """
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0",
         "-af", f"aresample={rate}:resampler=soxr" if _has_soxr() else f"aresample={rate}",
         "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise SliceError(f"Cannot decode file: {_clean_err(proc.stderr.decode(errors='replace'), path)}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    channels = probe_channels(path)
    if channels > 1:
        raw = raw[: len(raw) - len(raw) % channels].reshape(-1, channels)
        return np.abs(raw).max(axis=1)
    return np.abs(raw)


_SOXR: bool | None = None


def _has_soxr() -> bool:
    global _SOXR
    if _SOXR is None:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-buildconf"],
                             capture_output=True, text=True).stdout
        _SOXR = "--enable-libsoxr" in out
    return _SOXR


def probe_channels(path: str) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=channels", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return int(out.split(",")[0])
    except ValueError:
        return 1


def db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def amp_to_db(amp: float) -> float:
    return 20.0 * math.log10(amp) if amp > 0 else -math.inf


@dataclass
class DetectSettings:
    threshold_db: float = -48.0   # level considered "sound"
    window_ms: float = 10.0       # RMS window
    keep_start_ms: float = 0.0    # silence to leave before the first sound
    keep_end_ms: float = 0.0      # silence to leave after the last sound
    follow_fades: bool = True     # extend past the threshold until the noise floor


FADE_MARGIN_DB = 6.0   # a fade counts as finished within this much of the floor...
INAUDIBLE_DB = -70.0   # ...or once it is below this, whatever the floor is


def settle_fade(db: np.ndarray, edge: int, quiet_end: int, forward: bool) -> int:
    """Follow a fade from window `edge` (first quiet window past the sound) into
    the quiet region up to `quiet_end`, and return the window where the level
    has settled to the region's noise floor.

    forward=True walks a fade-out to the right; False walks a fade-in leftwards
    (then quiet_end < edge)."""
    lo, hi = (edge, quiet_end) if forward else (quiet_end, edge + 1)
    region = db[max(0, lo):max(0, hi)]
    if region.size == 0:
        return edge
    floor = region.min()
    settled = np.nonzero(region <= max(floor + FADE_MARGIN_DB, INAUDIBLE_DB))[0]
    if settled.size == 0:
        return edge
    return lo + int(settled[0] if forward else settled[-1] + 1)


def detect_bounds(samples: np.ndarray, settings: DetectSettings,
                  rate: int = ENVELOPE_RATE) -> tuple[float, float] | None:
    """Return (start, end) in seconds of the non-silent region, or None if all silent."""
    if samples.size == 0:
        return None
    win = max(1, int(rate * settings.window_ms / 1000))
    n = samples.size // win
    if n == 0:
        return None
    blocks = samples[: n * win].astype(np.float64).reshape(n, win)
    rms = np.sqrt((blocks ** 2).mean(axis=1))
    loud = np.nonzero(rms >= db_to_amp(settings.threshold_db))[0]
    if loud.size == 0:
        return None
    total = samples.size / rate
    first, last = int(loud[0]), int(loud[-1]) + 1  # window indices; `last` is exclusive
    if settings.follow_fades:
        with np.errstate(divide="ignore"):
            db = 20 * np.log10(np.maximum(rms, 1e-7))
        last = settle_fade(db, last, n, forward=True)
        first = settle_fade(db, first - 1, 0, forward=False)
    start = first * win / rate - settings.keep_start_ms / 1000
    end = last * win / rate + settings.keep_end_ms / 1000
    return max(0.0, start), min(total, end)


def envelope_peaks(samples: np.ndarray, buckets: int) -> np.ndarray:
    """Per-bucket peak amplitude for drawing a waveform `buckets` wide."""
    if samples.size == 0 or buckets <= 0:
        return np.zeros(max(buckets, 0), dtype=np.float32)
    edges = np.linspace(0, samples.size, buckets + 1).astype(np.int64)
    edges[-1] = samples.size
    # reduceat needs strictly valid start indices
    starts = np.minimum(edges[:-1], samples.size - 1)
    peaks = np.maximum.reduceat(samples, starts)
    peaks[edges[1:] <= edges[:-1]] = 0.0
    return peaks


# ------------------------------------------------------------------ splitting

@dataclass
class SplitSettings:
    threshold_db: float = -45.0  # below this counts as a gap between tracks
    min_gap_s: float = 1.0       # shorter quiet stretches are ignored
    position: str = "middle"     # where in the gap to cut: "start" | "middle" | "end"
    window_ms: float = 50.0


@dataclass
class Gap:
    start: float     # where the previous sound's fade has settled to the floor
    end: float       # where the next sound starts rising off the floor
    split: float     # chosen cut point inside the gap
    floor_db: float  # quietest level inside the gap


def loudness_db(samples: np.ndarray, window_ms: float = 50.0,
                rate: int = ENVELOPE_RATE) -> np.ndarray:
    """RMS level in dBFS for consecutive windows of `window_ms`."""
    win = max(1, int(rate * window_ms / 1000))
    n = samples.size // win
    if n == 0:
        return np.zeros(0)
    blocks = samples[: n * win].astype(np.float64).reshape(n, win)
    rms = np.sqrt((blocks ** 2).mean(axis=1))
    with np.errstate(divide="ignore"):
        return 20 * np.log10(np.maximum(rms, 1e-7))


def level_at(samples: np.ndarray, t: float, window_ms: float = 50.0,
             rate: int = ENVELOPE_RATE) -> float:
    """RMS level (dBFS) of the `window_ms` window centred on `t`."""
    half = int(rate * window_ms / 2000)
    c = int(t * rate)
    seg = samples[max(0, c - half): c + half].astype(np.float64)
    if seg.size == 0:
        return -math.inf
    return amp_to_db(float(np.sqrt((seg ** 2).mean())))


def find_gaps(samples: np.ndarray, settings: SplitSettings,
              start: float = 0.0, end: float | None = None,
              rate: int = ENVELOPE_RATE) -> list[Gap]:
    """Quiet stretches strictly inside [start, end] that are long enough to be
    a break between tracks (leading/trailing silence is left to trimming)."""
    db = loudness_db(samples, settings.window_ms, rate)
    if db.size == 0:
        return []
    w = settings.window_ms / 1000
    end = samples.size / rate if end is None else end
    quiet = db < settings.threshold_db
    # run boundaries of the quiet mask
    edges = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0])))
    run_starts = np.nonzero(edges == 1)[0]
    run_ends = np.nonzero(edges == -1)[0]
    gaps = []
    for a, b in zip(run_starts, run_ends):
        ta, tb = a * w, b * w
        if ta <= start + w or tb >= end - w:  # touches an edge: that's trim territory
            continue
        if tb - ta < settings.min_gap_s:
            continue
        # Below-threshold is not the same as finished: let fades settle first.
        fa = settle_fade(db, int(a), int(b), forward=True) * w
        fb = settle_fade(db, int(b) - 1, int(a), forward=False) * w
        if fb < fa:
            fa = fb = (fa + fb) / 2
        cut = {"start": fa, "end": fb}.get(settings.position, (fa + fb) / 2)
        gaps.append(Gap(fa, fb, cut, float(db[a:b].min())))
    return gaps


def snap_to_quiet(samples: np.ndarray, t: float, radius: float = 1.0,
                  rate: int = ENVELOPE_RATE) -> float:
    """Move `t` to the quietest spot within ±radius s (nearest one on ties)."""
    lo = max(0, int((t - radius) * rate))
    seg = samples[lo: int((t + radius) * rate)]
    db = loudness_db(seg, 20.0, rate)
    if db.size == 0:
        return t
    floor = db.min()
    cands = np.nonzero(db <= floor + 1.0)[0]
    times = lo / rate + (cands + 0.5) * 0.02
    return float(times[np.argmin(np.abs(times - t))])


def plan_parts(samples: np.ndarray, start: float, end: float, splits: list[float],
               excluded: set[int] | frozenset = frozenset(),
               trim: DetectSettings | None = None,
               rate: int = ENVELOPE_RATE) -> list[tuple[int, float, float]]:
    """Cut [start, end] at `splits` into parts; returns (index, start, end) of the
    parts to write. With `trim`, each part's own leading/trailing silence is
    removed (parts that are entirely silent are dropped)."""
    cuts = [start] + sorted(x for x in splits if start < x < end) + [end]
    parts = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if i in excluded:
            continue
        if trim is not None and len(cuts) > 2:
            seg = samples[int(a * rate): int(b * rate)]
            r = detect_bounds(seg, trim, rate)
            if r is None:
                continue
            a, b = a + r[0], a + r[1]
        parts.append((i, a, b))
    return parts


@dataclass
class Edit:
    start: float
    end: float
    fade_in: float = 0.0
    fade_out: float = 0.0
    gain_db: float = 0.0
    normalize_db: float | None = None  # target peak in dBFS, or None

    @property
    def needs_filter(self) -> bool:
        return (self.fade_in > 0 or self.fade_out > 0 or abs(self.gain_db) > 1e-6
                or self.normalize_db is not None)


@dataclass
class OutputSettings:
    mode: str = "suffix"        # "suffix" | "folder" | "overwrite"
    suffix: str = "_trimmed"
    folder: str = ""
    backup: bool = True         # for overwrite: keep original as name.bak.ext
    force_reencode: bool = False


def output_path(src: str, out: OutputSettings, part: int | None = None) -> str:
    """Destination for `src`; `part` (1-based) names one piece of a split file."""
    d, name = os.path.split(src)
    stem, ext = os.path.splitext(name)
    tag = f" - {part:02d}" if part is not None else ""
    if out.mode == "overwrite":
        if part is not None:
            raise SliceError("Can't overwrite the original with several parts; "
                             "save with a suffix or into a folder")
        return src
    if out.mode == "folder":
        if not out.folder:
            raise SliceError("No output folder chosen")
        return os.path.join(out.folder, f"{stem}{tag}{ext}")
    return os.path.join(d, f"{stem}{out.suffix}{tag}{ext}")


def measure_peak_db(path: str, start: float, end: float) -> float:
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-nostdin", "-hide_banner", "-ss", f"{start:.6f}",
         "-to", f"{end:.6f}", "-i", path, "-map", "0:a:0", "-af", "volumedetect",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r"max_volume:\s*(-?[\d.]+|-inf) dB", proc.stderr)
    if not m or m.group(1) == "-inf":
        return -math.inf
    return float(m.group(1))


def _packets_near(path: str, t: float) -> list[tuple[float, float]]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-read_intervals", f"{max(0.0, t - 3):.3f}%{t + 1:.3f}",
         "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    ).stdout
    pkts = []
    for line in out.splitlines():
        parts = line.strip().strip(",").split(",")
        try:
            pkts.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    return pkts


def packet_bounds(path: str, start: float, end: float) -> tuple[float, float]:
    """Widen [start, end] to whole packets: start of the packet containing
    `start`, end of the packet containing `end`."""
    eps = 1e-4
    ps = start
    pk = [p for p in _packets_near(path, start) if p[0] <= start + eps]
    if pk:
        ps = max(p[0] for p in pk)
    pe = end
    pk = [p for p in _packets_near(path, end) if p[0] < end and p[0] + p[1] >= end - eps]
    if pk:
        pe = max(p[0] + p[1] for p in pk)
    return max(0.0, ps - eps), pe + eps


def _encoder_args(info: AudioInfo) -> list[str]:
    c = info.codec
    if c.startswith("pcm_"):
        return ["-c:a", c]
    if c == "flac":
        fmt = "s32" if (info.bits_per_raw_sample or 16) > 16 else "s16"
        return ["-c:a", "flac", "-sample_fmt", fmt, "-compression_level", "8"]
    if c == "alac":
        fmt = "s32p" if (info.bits_per_raw_sample or 16) > 16 else "s16p"
        return ["-c:a", "alac", "-sample_fmt", fmt]
    if c in LOSSY_ENCODERS:
        args = ["-c:a", LOSSY_ENCODERS[c]]
        if info.bit_rate:
            br = info.bit_rate
            if c == "mp3":  # snap to a valid MP3 bitrate
                valid = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
                br = min(valid, key=lambda v: abs(v * 1000 - br)) * 1000
            args += ["-b:a", str(br)]
        elif c == "mp3":
            args += ["-q:a", "0"]
        return args
    if c in LOSSLESS_CODECS:
        raise SliceError(f"Re-encoding {c.upper()} is not supported; output would need a different format")
    raise SliceError(f"Don't know how to re-encode {c.upper()} audio")


def build_command(info: AudioInfo, edit: Edit, dest: str,
                  out: OutputSettings, normalize_gain_db: float = 0.0,
                  metadata: dict[str, str] | None = None) -> tuple[list[str], bool]:
    """Return (ffmpeg argv, lossless_copy?)."""
    start = max(0.0, edit.start)
    end = min(info.duration, edit.end) if info.duration else edit.end
    if end <= start:
        raise SliceError("End must be after start")
    length = end - start

    copy = not edit.needs_filter and not info.lossless and not out.force_reencode
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    if copy:
        # Input-side seeking lands on whatever page/packet the demuxer finds
        # (up to ~0.5 s early for Ogg). Instead, read from the top and let
        # ffmpeg drop packets, using packet-aligned bounds so the packets
        # holding the first/last sound are always kept.
        pstart, pend = packet_bounds(info.path, start, end)
        cmd += ["-i", info.path, "-ss", f"{pstart:.6f}", "-to", f"{pend:.6f}"]
    else:
        cmd += ["-ss", f"{start:.6f}", "-to", f"{end:.6f}", "-i", info.path]
    cmd += ["-map", "0:a:0", "-map_metadata", "0"]

    ext = os.path.splitext(dest)[1].lower()
    cover_ok = info.has_cover and ext in {".mp3", ".m4a", ".m4b", ".mp4", ".flac"}
    if cover_ok:
        cmd += ["-map", "0:v?", "-c:v", "copy", "-disposition:v", "attached_pic"]

    if copy:
        cmd += ["-c:a", "copy"]
    else:
        filters = []
        gain = edit.gain_db + normalize_gain_db
        if abs(gain) > 1e-6:
            filters.append(f"volume={gain:.4f}dB")
        if edit.fade_in > 0:
            filters.append(f"afade=t=in:st=0:d={min(edit.fade_in, length):.6f}:curve=tri")
        if edit.fade_out > 0:
            fo = min(edit.fade_out, length)
            filters.append(f"afade=t=out:st={length - fo:.6f}:d={fo:.6f}:curve=tri")
        if filters:
            cmd += ["-af", ",".join(filters)]
        cmd += _encoder_args(info)
        cmd += ["-ar", str(info.sample_rate)]

    for k, v in (metadata or {}).items():
        cmd += ["-metadata", f"{k}={v}"]
    if ext == ".mp3":
        cmd += ["-id3v2_version", "3", "-write_xing", "1"]
    if ext in {".m4a", ".m4b", ".mp4"}:
        cmd += ["-movflags", "+faststart"]
    cmd += [dest]
    return cmd, copy


@dataclass
class Result:
    src: str
    dest: str
    copied: bool
    removed_start: float
    removed_end: float
    messages: list[str] = field(default_factory=list)


def process(info: AudioInfo, edit: Edit, out: OutputSettings,
            part: int | None = None, metadata: dict[str, str] | None = None) -> Result:
    """Write the edited file. Writes to a temp file first, then moves into place."""
    dest = output_path(info.path, out, part)
    dest_dir = os.path.dirname(dest) or "."
    os.makedirs(dest_dir, exist_ok=True)
    if os.path.abspath(dest) == os.path.abspath(info.path) and out.mode != "overwrite":
        raise SliceError("Output would overwrite the source; pick a suffix or folder")

    norm_gain = 0.0
    msgs: list[str] = []
    if edit.normalize_db is not None:
        peak = measure_peak_db(info.path, edit.start, edit.end)
        if math.isfinite(peak):
            norm_gain = edit.normalize_db - peak
            msgs.append(f"normalize: peak {peak:.1f} dBFS → {edit.normalize_db:.1f} dBFS")

    ext = os.path.splitext(dest)[1]
    fd, tmp = tempfile.mkstemp(prefix=".soundslicer-", suffix=ext, dir=dest_dir)
    os.close(fd)
    try:
        cmd, copied = build_command(info, edit, tmp, out, norm_gain, metadata)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or os.path.getsize(tmp) == 0:
            raise SliceError(f"ffmpeg failed on {os.path.basename(info.path)}: "
                             f"{proc.stderr.strip()[-600:]}")
        if out.mode == "overwrite" and out.backup:
            stem, e = os.path.splitext(info.path)
            bak = f"{stem}.bak{e}"
            n = 1
            while os.path.exists(bak):
                bak = f"{stem}.bak{n}{e}"
                n += 1
            shutil.copy2(info.path, bak)
            msgs.append(f"backup: {os.path.basename(bak)}")
        try:
            shutil.copystat(info.path, tmp)  # keep permissions
        except OSError:
            pass
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    msgs.insert(0, "lossless stream copy" if copied else
                ("re-encoded (lossless codec)" if info.lossless else "re-encoded"))
    return Result(info.path, dest, copied, edit.start, max(0.0, info.duration - edit.end), msgs)


def process_parts(info: AudioInfo, parts: list[tuple[int, float, float]],
                  template: Edit, out: OutputSettings) -> list[Result]:
    """Write each (index, start, end) part. A single part is written like a
    plain trim; several get " - 01", " - 02"... names and track numbers."""
    if not parts:
        raise SliceError("Nothing to write: every part is excluded or silent")
    if len(parts) == 1:
        _i, a, b = parts[0]
        return [process(info, _with_bounds(template, a, b), out)]
    results = []
    n = len(parts)
    for k, (_i, a, b) in enumerate(parts, 1):
        results.append(process(info, _with_bounds(template, a, b), out, part=k,
                               metadata={"track": f"{k}/{n}"}))
    return results


def _with_bounds(e: Edit, a: float, b: float) -> Edit:
    return Edit(a, b, e.fade_in, e.fade_out, e.gain_db, e.normalize_db)


def fmt_time(t: float) -> str:
    if not math.isfinite(t):
        return "--:--"
    neg = t < 0
    t = abs(t)
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    body = f"{h}:{m:02d}:{s:06.3f}" if h else f"{m}:{s:06.3f}"
    return ("-" if neg else "") + body

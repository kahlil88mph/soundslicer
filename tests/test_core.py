"""Run with: python3 -m pytest tests   (or: python3 tests/test_core.py)"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soundslicer import core  # noqa: E402


def make_file(path, codec_args):
    """1.5 s silence + 3 s tone + 2 s silence."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=1.5",
         "-f", "lavfi", "-i", "sine=f=440:r=44100:d=3",
         "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=2",
         "-filter_complex",
         "[1]aformat=channel_layouts=stereo[t];[0][t][2]concat=n=3:v=0:a=1",
         *codec_args, path], check=True)


class DetectTests(unittest.TestCase):
    def test_bounds(self):
        rate = core.ENVELOPE_RATE
        s = np.zeros(rate * 5, dtype=np.float32)
        s[rate:rate * 3] = 0.5
        start, end = core.detect_bounds(s, core.DetectSettings(-40))
        self.assertAlmostEqual(start, 1.0, places=2)
        self.assertAlmostEqual(end, 3.0, places=2)

    def test_keep_padding(self):
        rate = core.ENVELOPE_RATE
        s = np.zeros(rate * 5, dtype=np.float32)
        s[rate:rate * 3] = 0.5
        start, end = core.detect_bounds(s, core.DetectSettings(-40, keep_start_ms=200,
                                                               keep_end_ms=5000))
        self.assertAlmostEqual(start, 0.8, places=2)
        self.assertAlmostEqual(end, 5.0, places=2)  # clamped to file length

    def test_all_silent(self):
        self.assertIsNone(core.detect_bounds(np.zeros(8000, np.float32), core.DetectSettings()))


def tone(rate, secs, amp=0.5, fade_out=0.0, fade_in=0.0):
    n = int(rate * secs)
    env = np.full(n, amp, dtype=np.float32)
    if fade_out:
        k = int(rate * fade_out)
        env[-k:] *= np.linspace(1, 0, k)
    if fade_in:
        k = int(rate * fade_in)
        env[:k] *= np.linspace(0, 1, k)
    return env  # load_samples gives |amplitude|, so an envelope stands in for audio


class SplitTests(unittest.TestCase):
    rate = core.ENVELOPE_RATE

    def album(self):
        z = lambda s: np.zeros(int(self.rate * s), np.float32)  # noqa: E731
        # 1 s sil | 5 s song with 3 s fade-out | 1.5 s gap | 3 s song | 2 s gap | 4 s w/ fade-in | 1 s
        return np.concatenate([z(1), tone(self.rate, 5, fade_out=3), z(1.5), tone(self.rate, 3),
                               z(2), tone(self.rate, 4, fade_in=1), z(1)])

    def test_follow_fades_keeps_tail(self):
        s = self.album()[: self.rate * 7]  # first song + gap
        follow = core.detect_bounds(s, core.DetectSettings())
        plain = core.detect_bounds(s, core.DetectSettings(follow_fades=False))
        self.assertLess(plain[1], follow[1] - 0.01)  # threshold cuts into the fade...
        self.assertAlmostEqual(follow[1], 6.0, delta=0.02)  # ...following keeps it all

    def test_find_gaps(self):
        s = self.album()
        b = core.detect_bounds(s, core.DetectSettings())
        gaps = core.find_gaps(s, core.SplitSettings(), *b)
        self.assertEqual(len(gaps), 2)
        self.assertAlmostEqual(gaps[0].start, 6.0, delta=0.06)  # fade fully settled
        self.assertAlmostEqual(gaps[0].end, 7.5, delta=0.06)
        self.assertAlmostEqual(gaps[1].end, 12.5, delta=0.06)   # fade-in start, not threshold
        self.assertEqual(core.find_gaps(s, core.SplitSettings(min_gap_s=1.8), *b)[0].start,
                         gaps[1].start)

    def test_plan_parts(self):
        s = self.album()
        b = core.detect_bounds(s, core.DetectSettings())
        splits = [g.split for g in core.find_gaps(s, core.SplitSettings(), *b)]
        parts = core.plan_parts(s, *b, splits, excluded={1}, trim=core.DetectSettings())
        self.assertEqual([p[0] for p in parts], [0, 2])
        self.assertAlmostEqual(parts[0][2], 6.0, delta=0.02)
        self.assertAlmostEqual(parts[1][1], 12.5, delta=0.02)

    def test_snap_to_quiet(self):
        s = self.album()
        self.assertTrue(6.0 <= core.snap_to_quiet(s, 5.8, radius=1.0) <= 7.5)


class PartBookkeepingTests(unittest.TestCase):
    def test_excluded_parts_spec(self):
        from soundslicer.cli import excluded_parts
        self.assertEqual(excluded_parts(5, "1,3-4", False), {1, 4})
        self.assertEqual(excluded_parts(3, "-1", False), {0, 1})
        self.assertEqual(excluded_parts(3, None, True), {2})

    def test_track_split_edits(self):
        try:
            from soundslicer.gui import Track
        except (ImportError, ValueError):
            self.skipTest("GTK not available")
        t = Track("x", start=0, end=10, splits=[3.0, 6.0], excluded={2})
        t.add_split(1.0)            # parts shift right
        self.assertEqual(t.excluded, {3})
        t.add_split(8.0)            # splitting an excluded part excludes both halves
        self.assertEqual(t.excluded, {3, 4})
        t.remove_split(3)           # merging two excluded parts keeps it excluded
        self.assertEqual(t.excluded, {3})
        t.remove_split(0)
        self.assertEqual(t.splits, [3.0, 6.0])
        self.assertEqual(t.excluded, {2})


class FormatTests(unittest.TestCase):
    FORMATS = {
        "a.mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
        "a.flac": ["-c:a", "flac"],
        "a.wav": ["-c:a", "pcm_s16le"],
        "a.ogg": ["-c:a", "libvorbis"],
        "a.opus": ["-c:a", "libopus"],
        "a.m4a": ["-c:a", "aac"],
    }

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        for name, args in cls.FORMATS.items():
            make_file(os.path.join(cls.dir.name, name), args)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def _trim(self, name, edit_kw=None):
        path = os.path.join(self.dir.name, name)
        info = core.probe(path)
        b = core.detect_bounds(core.load_samples(path), core.DetectSettings())
        # start is exact; the end may run a little long because fade-following
        # keeps the codec's decaying tail after the abrupt stop (never cuts early)
        self.assertAlmostEqual(b[0], 1.5, delta=0.02)
        self.assertGreaterEqual(b[1], 4.48)
        self.assertLess(b[1], 4.7)
        res = core.process(info, core.Edit(*b, **(edit_kw or {})),
                           core.OutputSettings(mode="suffix", suffix="_out"))
        return info, res, core.probe(res.dest)

    def test_trim_each_format(self):
        for name in self.FORMATS:
            with self.subTest(name):
                info, res, out = self._trim(name)
                self.assertEqual(out.codec, info.codec)
                self.assertGreater(out.duration, 2.96)
                self.assertLess(out.duration, 3.25)
                self.assertEqual(res.copied, not info.lossless)

    def test_fade_forces_reencode(self):
        _info, res, out = self._trim("a.mp3", {"fade_out": 0.5})
        self.assertFalse(res.copied)
        self.assertAlmostEqual(out.duration, 3.0, delta=0.06)

    def test_split_output(self):
        path = os.path.join(self.dir.name, "a.mp3")
        info = core.probe(path)
        res = core.process_parts(info, [(0, 1.5, 3.0), (1, 3.0, 4.5)], core.Edit(0, 0),
                                 core.OutputSettings(mode="suffix", suffix="_s"))
        self.assertEqual([os.path.basename(r.dest) for r in res], ["a_s - 01.mp3", "a_s - 02.mp3"])
        with self.assertRaises(core.SliceError):
            core.process_parts(info, [(0, 1.5, 3.0), (1, 3.0, 4.5)], core.Edit(0, 0),
                               core.OutputSettings(mode="overwrite"))

    def test_overwrite_keeps_backup(self):
        path = os.path.join(self.dir.name, "ow.flac")
        make_file(path, ["-c:a", "flac"])
        info = core.probe(path)
        core.process(info, core.Edit(1.5, 4.5), core.OutputSettings(mode="overwrite"))
        self.assertAlmostEqual(core.probe(path).duration, 3.0, delta=0.01)
        self.assertAlmostEqual(core.probe(os.path.join(self.dir.name, "ow.bak.flac")).duration,
                               6.5, delta=0.01)


if __name__ == "__main__":
    unittest.main()

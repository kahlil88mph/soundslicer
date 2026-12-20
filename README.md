<img src="data/icons/io.github.soundslicer.svg" width="96" align="right" alt="">

# SoundSlicer

An mpTrim-style tool for Linux. It finds and removes the silence at the start and
end of audio files, one file at a time or in batches, with optional fades, gain and
peak normalization. It has a GTK4/libadwaita GUI and a command-line mode.

## Why not an existing tool?

Linux has no native app that does what mpTrim does: batch silence trimming with a
waveform preview that leaves MP3s un-re-encoded. The closest options each fall short:

| Tool | Gap |
|---|---|
| Audacity | One file at a time (macros help), and it always re-encodes lossy files |
| `sox silence` / `ffmpeg silenceremove` | Command line only, no preview, always re-encodes |
| mp3splt / mp3DirectCut (Wine) | MP3 only (mp3DirectCut also needs Wine), no batch auto-detection with preview |

## Features

- **Formats:** MP3, FLAC, WAV (16/24/32-bit), AIFF, Ogg Vorbis, Opus, AAC/M4A,
  ALAC, WMA, and anything else ffmpeg can decode
- **Lossless where possible:**
  - Trimming lossy files (MP3, AAC, Vorbis, Opus, WMA) only copies the
    compressed frames, so quality doesn't change. Cuts land on codec packet
    boundaries, which are about 20–45 ms apart.
  - Lossless files are re-encoded with the same codec and bit depth. The
    output is bit-exact and the cuts are sample-accurate.
  - Fades, gain or normalization require a re-encode. Lossy files are
    re-encoded at their original bitrate.
- **Tags and cover art are kept.**
- **Silence detection** uses an adjustable threshold, and you can choose how much
  silence to keep before and after the sound.
- **Fade-safe:** a fade drops below the threshold before it actually ends, so cutting
  at the threshold clips its tail. SoundSlicer instead follows each fade until it
  settles at the noise floor (or below −70 dBFS) and cuts there. Turn this off with
  *Follow fades* / `--no-follow-fades`.
- **Split points** handle two common cases:
  - a whole album saved as one file
  - a song (for example a YouTube download) followed by a spoken outro
  SoundSlicer finds the gaps, places a cut in each one, and writes each part as
  its own file, numbered `name - 01`, `name - 02` with track tags set. You can
  leave parts out, such as the outro.
- **GUI:**
  - waveform with draggable start/end markers
  - preview buttons for the start, the end, or the whole kept region
  - drag-and-drop for files and folders
  - per-file trims that you can adjust by hand
- **Safe output:** each result is written to a temporary file and then moved into
  place. You can save with a suffix (`song_trimmed.mp3`), into a folder, or over
  the original, which keeps a `.bak` copy unless you turn that off.

## Requirements

`ffmpeg`, Python ≥ 3.10, `python-numpy`, `python-gobject`, `gtk4`, `libadwaita`,
`gst-plugins-base`/`gst-plugins-good` (preview playback). On Arch:

```bash
sudo pacman -S --needed ffmpeg python-numpy python-gobject gtk4 libadwaita gst-plugins-good
```

## Run / install

```bash
./bin/soundslicer song1.mp3 album/
```

```bash
./install.sh
```

`install.sh` links `soundslicer` and `soundslicer-cli` into `~/.local/bin` and
adds a menu entry with the app icon.

### Splitting in the GUI

1. Click **Find Splits**, or **Find in All** for every file in the list. Orange
   markers appear at the cut points.
2. If a gap was missed, raise the gap threshold or shorten the minimum gap.
   Double-click the waveform to add a split by hand; it snaps to the quietest
   point within ±0.5 s. Right-click a split to remove it.
3. Click any marker to open the **cut inspector**. It shows a zoomed graph of the
   level in dB around the marker, with the trim and gap thresholds drawn as lines,
   so you can see exactly where a fade reaches silence.
   - It warns if a fade is still audible on the other side of the cut.
   - Drag inside the graph to fine-tune the marker.
   - **▶ Up to cut** and **▶ From cut** play the 3 s on either side.
   - **Snap to quiet** moves the marker to the quietest point within 1 s.
4. In **Parts**, untick anything you don't want written, such as a spoken outro.

When a file is split, *Trim silence in each part* also removes the silence at the
edges of each part, using the silence detection settings (fade-following
included). *Cut* chooses where the cut goes within each gap:

- **Middle of the gap**
- **Right after the fade settles**: the silence goes to the next part
- **Just before the next sound**: the silence stays with the previous part

### GUI shortcuts

| Key | Action |
|---|---|
| Space / Esc | Play everything that will be written / stop |
| Ctrl+1 / Ctrl+2 | Play the first / last 4 s |
| Ctrl+3 / Ctrl+4 | Play the 3 s before / after the selected marker |
| `[` / `]` | Select the previous / next marker |
| `,` / `.` | Nudge the selected marker by 10 ms (100 ms with Shift) |
| S | Snap the selected marker to the quietest point nearby |
| Delete | Remove the selected split |
| Ctrl+O | Add files |

### Command line

```bash
soundslicer-cli -n -r ~/Music/podcasts
```

```bash
soundslicer-cli --keep-end 300 --fade-out 200 -o ~/trimmed *.flac
```

```bash
soundslicer-cli --overwrite -t -55 album/*.mp3
```

```bash
soundslicer-cli -n --split whole-album.flac
```

```bash
soundslicer-cli --split -o ~/Music/Album whole-album.flac
```

```bash
soundslicer-cli --split --drop-last --overwrite song-with-outro.opus
```

These commands do the following:

1. A dry run that only reports what would be trimmed.
2. Keeps 300 ms of silence after the sound, adds a fade-out, and writes the
   results to a folder.
3. Overwrites the originals, keeping `.bak` copies, with a more sensitive
   threshold.
4. A dry run that lists the parts an album would be split into.
5. Splits the album into tracks in `~/Music/Album`.
6. Keeps only the song and drops its outro, replacing the file (a `.bak` copy
   is kept). Overwriting works here because only one part is written.

`--parts` picks which parts to write, for example `--parts 1,3-5` or
`--parts -1` for the last part only. `--gap-threshold`, `--min-gap` and `--cut-at`
tune the splitting.

Run `soundslicer-cli --help` for every option, including `--no-start`/`--no-end`,
`--no-trim-parts`, `--gain`, `--normalize` and `--reencode`.

## Tests

```bash
python3 tests/test_core.py
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

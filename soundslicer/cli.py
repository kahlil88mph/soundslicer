"""Command-line batch trimming: soundslicer-cli [options] FILE..."""

from __future__ import annotations

import argparse
import os
import sys

from . import core


def collect(paths: list[str], recursive: bool) -> list[str]:
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            walker = os.walk(p) if recursive else [(p, [], os.listdir(p))]
            for root, _dirs, names in walker:
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in core.AUDIO_EXTENSIONS:
                        files.append(os.path.join(root, n))
        else:
            files.append(p)
    return files


def excluded_parts(n: int, spec: str | None, drop_last: bool) -> set[int]:
    """0-based indices of parts NOT to write, from a 1-based --parts list."""
    keep = set(range(n))
    if spec:
        keep = set()
        for chunk in spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "-" in chunk[1:]:
                a, b = chunk.split("-", 1) if not chunk.startswith("-") else (chunk, chunk)
                lo, hi = int(a), int(b)
            else:
                lo = hi = int(chunk)
            for k in range(lo, hi + 1):
                idx = k - 1 if k > 0 else n + k
                if 0 <= idx < n:
                    keep.add(idx)
    if drop_last:
        keep.discard(n - 1)
    return set(range(n)) - keep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="soundslicer-cli",
        description="Trim leading/trailing silence from audio files. Lossy files are "
                    "trimmed without re-encoding unless fades or gain are requested.")
    ap.add_argument("files", nargs="+", help="audio files or folders")
    ap.add_argument("-r", "--recursive", action="store_true", help="descend into sub-folders")
    g = ap.add_argument_group("detection")
    g.add_argument("-t", "--threshold", type=float, default=-48.0, metavar="DB",
                   help="level (dBFS) treated as sound (default -48)")
    g.add_argument("--keep-start", type=float, default=0, metavar="MS",
                   help="silence to keep before the first sound (ms)")
    g.add_argument("--keep-end", type=float, default=0, metavar="MS",
                   help="silence to keep after the last sound (ms)")
    g.add_argument("--no-start", action="store_true", help="don't trim the beginning")
    g.add_argument("--no-end", action="store_true", help="don't trim the end")
    g.add_argument("--no-follow-fades", action="store_true",
                   help="cut exactly at the threshold instead of keeping fade tails "
                        "until they reach the noise floor")
    g = ap.add_argument_group("splitting (e.g. an album in one file, or a song with a spoken outro)")
    g.add_argument("--split", action="store_true", help="split at gaps between sounds")
    g.add_argument("--gap-threshold", type=float, default=-45.0, metavar="DB",
                   help="level (dBFS) below which audio counts as a gap (default -45)")
    g.add_argument("--min-gap", type=float, default=1.0, metavar="S",
                   help="shortest gap to split at, in seconds (default 1.0)")
    g.add_argument("--cut-at", choices=["middle", "start", "end"], default="middle",
                   help="where in the gap to cut: middle, start (right after the fade settles) "
                        "or end (just before the next sound)")
    g.add_argument("--parts", metavar="LIST",
                   help="only write these parts, e.g. 1,3-5 ; negative counts from the end "
                        "(-1 = last)")
    g.add_argument("--drop-last", action="store_true",
                   help="leave out the last part (e.g. a talk-over after the song)")
    g.add_argument("--no-trim-parts", action="store_true",
                   help="don't trim silence at the edges of each part")
    g = ap.add_argument_group("processing (forces re-encode of lossy files)")
    g.add_argument("--fade-in", type=float, default=0, metavar="MS")
    g.add_argument("--fade-out", type=float, default=0, metavar="MS")
    g.add_argument("--gain", type=float, default=0, metavar="DB", help="volume change in dB")
    g.add_argument("--normalize", type=float, default=None, metavar="DB",
                   help="scale so the peak hits this level (e.g. -1)")
    g = ap.add_argument_group("output")
    m = g.add_mutually_exclusive_group()
    m.add_argument("-s", "--suffix", default="_trimmed", help="output name suffix (default _trimmed)")
    m.add_argument("-o", "--output-dir", help="write results into this folder")
    m.add_argument("--overwrite", action="store_true", help="replace the originals")
    g.add_argument("--no-backup", action="store_true", help="with --overwrite, skip the .bak copy")
    g.add_argument("--reencode", action="store_true", help="re-encode even when copy is possible")
    ap.add_argument("-n", "--dry-run", action="store_true", help="only report what would be trimmed")
    args = ap.parse_args(argv)

    try:
        core.require_tools()
    except core.SliceError as e:
        print(e, file=sys.stderr)
        return 2

    det = core.DetectSettings(args.threshold, keep_start_ms=args.keep_start,
                              keep_end_ms=args.keep_end,
                              follow_fades=not args.no_follow_fades)
    split = core.SplitSettings(args.gap_threshold, args.min_gap, args.cut_at)
    out = core.OutputSettings(
        mode="overwrite" if args.overwrite else ("folder" if args.output_dir else "suffix"),
        suffix=args.suffix, folder=args.output_dir or "",
        backup=not args.no_backup, force_reencode=args.reencode)

    failures = 0
    for path in collect(args.files, args.recursive):
        name = os.path.basename(path)
        try:
            info = core.probe(path)
            samples = core.load_samples(path)
            bounds = core.detect_bounds(samples, det)
            if bounds is None:
                print(f"SKIP  {name}: entirely below {args.threshold} dBFS")
                continue
            start, end = bounds
            if args.no_start:
                start = 0.0
            if args.no_end:
                end = info.duration
            template = core.Edit(0, 0, args.fade_in / 1000, args.fade_out / 1000,
                                 args.gain, args.normalize)
            head = f"-{start:.3f}s start, -{max(0, info.duration - end):.3f}s end"
            splits = ([g.split for g in core.find_gaps(samples, split, start, end)]
                      if args.split else [])
            n_parts = len(splits) + 1
            excluded = excluded_parts(n_parts, args.parts, args.drop_last)
            parts = core.plan_parts(samples, start, end, splits, frozenset(excluded),
                                    None if args.no_trim_parts else det)
            if args.split:
                head += f", {n_parts} part(s)"
                if excluded:
                    head += f", leaving out {', '.join(str(i + 1) for i in sorted(excluded))}"
            if args.dry_run:
                print(f"PLAN  {name}: {head}")
                for i, a, b in parts:
                    print(f"        part {i + 1}: {core.fmt_time(a)} – {core.fmt_time(b)} "
                          f"({b - a:.2f} s)")
                continue
            results = core.process_parts(info, parts, template, out)
            dests = ", ".join(os.path.basename(r.dest) for r in results)
            print(f"OK    {name}: {head} → {dests} [{'; '.join(results[0].messages)}]")
        except core.SliceError as e:
            failures += 1
            print(f"FAIL  {name}: {e}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

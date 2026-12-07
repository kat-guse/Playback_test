import glob
import os
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import soundfile as sf
from opensoundscape.audio import Audio

# Note: AudioMoth Sync files encode only the UTC start timestamp in the filename
# ("<Receiver>_YYYYMMDD_HHMMSS.wav") and require duration checks.
#
# Beep times in the CSV (beep_start_s) are seconds from the start of the HOST file
# named in the 'filename' column. Each beep is converted to an absolute clock time
# using that host file's start, then to an offset in every receiver's own file, so
# recorders that started a second or two late/early are still aligned correctly.

# CONFIGURATION
CONFIG = {
    "audio_dir": Path("/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Synced_Files/"),
    "output_dir": Path("/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/CLIPS2"),
    "beeps_csv": Path("/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/manual_beep_timestamps.csv"),
    # only these grids and timestamp sessions listed here AND present in the csv are processed
    "targets": {
        "OKLG-3": ["20250522_163000", "20250522_160000", "20250522_170000"],
        "OKLG-4": ["20250604_170000", "20250604_173000"],
        "OKLG-5": ["20250602_160000"],
        "OKLG-6": ["20250608_160000"],
        "OKLG-8": ["20250615_163000", "20250615_170000", "20250612_160000"],
        "OKLG-9": ["20250615_150000", "20250615_153000"],
        "OKLG-10": ["20250622_160000", "20250622_163000", "20250622_170000"],
        "OKLG-11": ["20250620_173000", "20250620_180000"],
    },
    "start_tolerance_s": 2,     # a file counts as part of a session if its start is within this many seconds of the target
    "clip_length": 65,          # seconds
    "pre_beep_s": 2,            # seconds of audio before the beep starts
    "allow_clip_to_end": False,  # False = skip if the file can't supply the full clip; True = save a shorter clip
    "drop_receivers": ["Receiver1", "Receiver2"],
    "host_only": False,         # True = only clip the host file named in each CSV row
}

TS_FMT = "%Y%m%d_%H%M%S"
TOL = timedelta(seconds=CONFIG["start_tolerance_s"])

CONFIG["output_dir"].mkdir(parents=True, exist_ok=True)


def parse_start(name):
    """'OKLG-3-E1_20250522_163000(.WAV)' -> datetime of the file start."""
    stem = Path(name).stem
    return datetime.strptime("_".join(stem.split("_")[-2:]), TS_FMT)


# 1. READ CSV, CONVERT BEEPS TO ABSOLUTE TIMES, KEEP ONLY LISTED GRID/SESSIONS
beeps = pd.read_csv(CONFIG["beeps_csv"], sep=None, engine="python", dtype=str)
beeps.columns = beeps.columns.str.strip()

required = ["row_id", "grid", "host_ARU", "filename", "beep_num", "beep_start_s"]
missing = [c for c in required if c not in beeps.columns]
if missing:
    raise SystemExit(f"CSV is missing columns: {missing}")

beeps["beep_start_s"] = beeps["beep_start_s"].astype(float)
beeps["host_start"] = beeps["filename"].apply(parse_start)
beeps["abs_beep"] = beeps["host_start"] + pd.to_timedelta(beeps["beep_start_s"], unit="s")

target_dt = {
    (g, ts): datetime.strptime(ts, TS_FMT)
    for g, tss in CONFIG["targets"].items() for ts in tss
}


def match_target(grid, host_start):
    """Return the target timestamp this CSV row belongs to (within tolerance), else None."""
    for (g, ts), dt in target_dt.items():
        if g == grid and abs(host_start - dt) <= TOL:
            return ts
    return None


beeps["session"] = [match_target(g, h) for g, h in zip(beeps["grid"], beeps["host_start"])]

ignored = beeps[beeps["session"].isna()]
if not ignored.empty:
    ign = sorted(set(zip(ignored["grid"], ignored["filename"].str.split("_").str[-2:].str.join("_"))))
    print(f"[INFO] In CSV but not in your targets (ignored): {ign}")

beeps = beeps[beeps["session"].notna()].copy()

# Keep only the first beep of each playback (beep_num == 1)
beeps = beeps[pd.to_numeric(beeps["beep_num"], errors="coerce") == 1].copy()

matched_pairs = set(zip(beeps["grid"], beeps["session"]))
not_in_csv = sorted(set(target_dt) - matched_pairs)
if not_in_csv:
    print(f"[INFO] In your targets but not in CSV (nothing to do): {not_in_csv}")

print(f"Playbacks to clip (first beep only): {len(beeps)} across {len(matched_pairs)} grid/session pair(s)")
if beeps.empty:
    raise SystemExit("No CSV rows match your grid/timestamp targets.")

# 2. FIND FILES FOR EACH GRID + SESSION AND CUT CLIPS
n_written = 0
for (grid, ts), group in beeps.groupby(["grid", "session"]):
    target_start = target_dt[(grid, ts)]
    date = ts[:8]

    # Only look inside this grid's folder, only at files from the same date
    pattern = os.path.join(CONFIG["audio_dir"], f"{grid}-Sync2", "**",
                           f"*{date}_*.[Ww][Aa][Vv]")
    files = []
    for filepath in sorted(set(glob.glob(pattern, recursive=True))):
        try:
            start = parse_start(filepath)
        except ValueError:
            continue
        if abs(start - target_start) <= TOL:
            files.append((Path(filepath), start))

    if not files:
        print(f"[WARN] No files found for {grid} {ts}")
        continue

    for p, file_start in files:
        receiver = p.stem.split("_")[0]
        if receiver in CONFIG["drop_receivers"]:
            continue

        rows = group[group["filename"] == p.stem] if CONFIG["host_only"] else group
        if rows.empty:
            continue

        shift = (file_start - target_start).total_seconds()
        if shift != 0:
            print(f"[NOTE] {p.name} starts {shift:+.0f}s from {ts}; offsets adjusted")

        dur = None        # file length, read from the header only when needed

        for row in rows.itertuples():
            out_name = (f"{receiver}_{ts}_row{row.row_id}_host{row.host_ARU}"
                        f"_beep{row.beep_num}.wav")
            out_path = CONFIG["output_dir"] / out_name
            if out_path.exists():
                continue

            if dur is None:
                dur = sf.info(str(p)).duration      # fast: header only, no audio loaded

            # beep position inside THIS file, using real clock time
            beep_in_file = (row.abs_beep - file_start).total_seconds()
            start_s = max(0.0, beep_in_file - CONFIG["pre_beep_s"])
            end_s = start_s + CONFIG["clip_length"]

            if end_s > dur:
                if CONFIG["allow_clip_to_end"] and start_s < dur:
                    print(f"[NOTE] {p.name}: only {dur - start_s:.1f}s of audio after the "
                          f"clip start; shortened clip {out_name}")
                    end_s = dur
                else:
                    print(f"[WARN] {p.name}: clip would end at {end_s:.1f}s but file is "
                          f"{dur:.1f}s long. Skipping {out_name}.")
                    continue

            # read ONLY the needed segment from the file
            clip = Audio.from_file(p, offset=start_s, duration=end_s - start_s)
            clip.save(out_path)
            n_written += 1

print(f"Done. Wrote {n_written} clip(s) to {CONFIG['output_dir']}")

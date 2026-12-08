"""
Builds the localization input for American Crow playback clips, WITHOUT rerunning HawkEars.

Reads HawkEars_labels1.csv (everything scored >= 0.05 on the playback clips), keeps crow
detections >= 0.10, and writes one file per grid with the columns the localization
script expects:
  detected_species, confidence, sensor_id, wav_path, clip_start_utc,
  original_start_s, original_end_s, original_mid_s

Each playback clip is treated as its own recording. Clips from the same playback event
(same date/time, row, host and beep) are given the SAME synthetic start time, so that
detections on different ARUs line up in time. Different events get start times one hour
apart, so they can never be clustered together.

ASSUMPTION: all clips from one event were cut from the synchronized recordings at the
same time window. If they were not, the time differences between ARUs will be wrong.
"""
import os
import re
import pandas as pd

SPECIES = "American Crow"
MIN_SCORE = 0.10

BASE = "/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis"
labels_path = os.path.join(BASE, "HawkEarsInitial", "HawkEars_labels1.csv")
clips_dir = os.path.join(BASE, "CLIPS2")
out_dir = os.path.join(BASE, "LocalizationTest")
os.makedirs(out_dir, exist_ok=True)

slug = SPECIES.replace(" ", "_")

df = pd.read_csv(labels_path)
df = df[(df["class_name"] == SPECIES) & (df["score"] >= MIN_SCORE)].copy()
print(f"{SPECIES} detections with score >= {MIN_SCORE}: {len(df)}")

# e.g. OKLG-3-D7_20250522_163000_row3_hostD7_beep1.wav
parts = df["filename"].str.extract(r"^(OKLG-\d+)-([A-Z]\d+)_(.*)\.wav$", flags=re.IGNORECASE)
df["grid"] = parts[0]
df["device"] = parts[1]
df["rest"] = parts[2]

bad = df["grid"].isna()
if bad.any():
    print(f"WARNING: {bad.sum()} filenames did not match the expected pattern and were dropped")
    df = df[~bad].copy()

df["sensor_id"] = df["grid"] + "-" + df["device"]
df["host_id"] = df["grid"] + "-" + df["rest"].str.extract(r"_host([A-Z]\d+)_")[0]
df["event"] = df["grid"] + "_" + df["rest"]          # one playback event / beep

# one synthetic clip start per event, one hour apart
events = sorted(df["event"].unique())
origin = {e: pd.Timestamp("2025-01-01") + pd.Timedelta(hours=i) for i, e in enumerate(events)}
df["clip_start_utc"] = df["event"].map(origin)
df["file_start_utc"] = df["clip_start_utc"]

df["wav_path"] = df["filename"].apply(lambda f: os.path.join(clips_dir, f))
df["detected_species"] = SPECIES
df["confidence"] = df["score"]
df["original_start_s"] = df["start_time"]
df["original_end_s"] = df["end_time"]
df["original_mid_s"] = (df["start_time"] + df["end_time"]) / 2

missing = ~df["wav_path"].apply(os.path.exists)
if missing.any():
    print(f"WARNING: {missing.sum()} clip files not found in {clips_dir}")

df = df.sort_values(["event", "start_time", "sensor_id"])

# one file per grid (the localization script uses one grid's coordinates at a time)
for grid, g in df.groupby("grid"):
    out_path = os.path.join(out_dir, f"{slug}_playback_{grid}.csv")
    g.to_csv(out_path, index=False)
    n_sensors = g.groupby("event")["sensor_id"].nunique()
    print(f"\n{grid}: {len(g)} detections, {g['event'].nunique()} events -> {out_path}")
    print(f"  events with crow detected on >= 4 ARUs (localizable): {(n_sensors >= 4).sum()}")
    print(f"  events with 1-3 ARUs (cannot be localized):          {(n_sensors < 4).sum()}")

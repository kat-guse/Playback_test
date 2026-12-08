import pandas as pd
import numpy as np
import os
import re
import json
from opensoundscape.localization.spatial_event import localize_events_parallel
from spatial_utils import SynchronizedRecorderArray, calc_speed_of_sound
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# 1. WHAT TO RUN  (edit these)
# ==========================================
SPECIES_TO_PROCESS = "American Crow"
GRID = "OKLG-8"

# Which playback event(s) to localize:
#   "first"  -> the first event in the file (good for a first test)
#   "all"    -> every event in the file
#   or an exact event name, e.g. "OKLG-8_20250615_163000_row28_hostA2_beep1"
#   (the script prints the list of events, with how many ARUs detected a crow in each)
EVENT = "all"
EXCLUDE_HOST = True

CONFIG = {
    "American Crow": {
        "bandpass": [500, 3500],   # starting guess: check against a crow spectrogram
        "min_channels": 4,
        "dist_filter": 60,
        "temp_window": 1.0
    }
}

# ==========================================
# 2. PATHS
# ==========================================
base         = '/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/'
coords_path  = base + 'RTK_Coordinates - BC Alberts (EPSG-2955).csv'
output_base  = base + 'Playback_Analysis/LocalizationTest/'

species_slug = SPECIES_TO_PROCESS.replace(' ', '_')
det_path     = os.path.join(output_base, f"{species_slug}_playback_{GRID}.csv")
os.makedirs(output_base, exist_ok=True)

# ==========================================
# 3. LOAD COORDINATES
# ==========================================
all_coords = pd.read_csv(coords_path)
grid_coords = all_coords[all_coords['localization_grid'] == GRID].copy()
grid_coords['device_id'] = grid_coords['device_id'].str.split('-').str[-1]

dups = grid_coords['device_id'].duplicated(keep=False)
if dups.any():
    print("WARNING: duplicated ARU ids in this grid (keeping the first of each):")
    print(grid_coords[dups][['device_id', 'ground_truth_easting', 'ground_truth_northing']])
grid_coords = grid_coords.drop_duplicates('device_id', keep='first').set_index('device_id')
grid_coords = grid_coords.rename(columns={
    'ground_truth_easting': 'x',
    'ground_truth_northing': 'y',
    'orthometric_height': 'z'
})[['x', 'y', 'z']]
Z_MEDIAN = float(grid_coords['z'].median())

# ==========================================
# 4. LOAD DETECTIONS, PICK EVENT(S), CREATE CANDIDATE EVENTS
# ==========================================
current_speed = calc_speed_of_sound(temperature=25)
array = SynchronizedRecorderArray(file_coords=grid_coords, speed_of_sound=current_speed)

df = pd.read_csv(det_path)
clips_dir = base + 'Playback_Analysis/CLIPS2/'
df['wav_path'] = df['filename'].apply(lambda f: os.path.join(clips_dir, f))
print("Clip files not found:", (~df['wav_path'].apply(os.path.exists)).sum())

if EXCLUDE_HOST:
    n0 = len(df)
    df = df[df['sensor_id'] != df['host_id']].copy()
    print(f"Excluded host ARU detections: {n0 - len(df)} removed, {len(df)} remain")
    
summary = (df.groupby('event')
             .agg(n_detections=('sensor_id', 'size'), n_arus=('sensor_id', 'nunique'))
             .reset_index())
print("\nPlayback events in this file:")
print(summary.to_string(index=False))

if EVENT == "all":
    tag = "all"
else:
    if EVENT == "first":
        EVENT = summary['event'].iloc[0]
    if EVENT not in set(summary['event']):
        raise SystemExit(f"Event '{EVENT}' not found. Pick one from the list above.")
    df = df[df['event'] == EVENT].copy()
    tag = EVENT
print(f"\nRunning: {tag}  ({len(df)} detections)")

suffix = "_nohost" if EXCLUDE_HOST else ""
unfiltered_path = os.path.join(output_base, f"{GRID}_{species_slug}_playback_UNFILTERED_{tag}{suffix}.csv")
diag_dir = os.path.join(output_base, f"diagnostics_{species_slug}")
os.makedirs(diag_dir, exist_ok=True)

spec_cfg = CONFIG[SPECIES_TO_PROCESS]
events = array.create_candidate_events(
    df,
    species_name=SPECIES_TO_PROCESS,
    min_n_receivers=spec_cfg["min_channels"],
    max_receiver_dist=spec_cfg["dist_filter"],
    temporal_window=spec_cfg["temp_window"],
    bandpass_range=spec_cfg["bandpass"]
)

if len(events) == 0:
    raise SystemExit("No candidate events found. Check detections, temp_window or dist_filter.")

# ==========================================
# 5. LOCALIZE
# ==========================================
def arr_to_json(x):
    if isinstance(x, np.ndarray):
        return json.dumps(x.tolist())
    return json.dumps(list(x))

def position_to_row(p):
    """Convert a PositionEstimate to a dict row; None if the localization failed."""
    loc       = np.asarray(p.location_estimate)
    residuals = np.asarray(p.distance_residuals)

    if not np.all(np.isfinite(loc)):
        return None
    if not np.all(np.isfinite(residuals)):
        return None
    # discard solutions with nonsense elevation (more than 2 km from the grid's median)
    if abs(loc[2] - Z_MEDIAN) > 2000:
        return None

    return {
        "class_name":                  p.class_name,
        "start_timestamp":             str(p.start_timestamp),
        "duration":                    float(p.duration),
        "pred_x":                      float(loc[0]),
        "pred_y":                      float(loc[1]),
        "pred_z":                      float(loc[2]),
        "mean_residual":               float(np.mean(np.abs(residuals))),
        "residual_rms":                float(np.sqrt(np.mean(residuals ** 2))),
        "mean_cc_max":                 float(np.mean(p.cc_maxs)),
        "receiver_files":              arr_to_json(p.receiver_files),
        "receiver_locations":          arr_to_json(p.receiver_locations),
        "receiver_start_time_offsets": arr_to_json(p.receiver_start_time_offsets),
        "tdoas":                       arr_to_json(p.tdoas),
        "cc_maxs":                     arr_to_json(p.cc_maxs),
        "distance_residuals":          arr_to_json(residuals),
        "location_estimate":           arr_to_json(loc),
    }

print(f"Localizing {len(events)} candidate events...")
localized_positions = localize_events_parallel(
    events,
    num_workers=4,
    localization_algorithm="least_squares"
)

if not localized_positions:
    raise SystemExit("Localization returned no results.")

rows = [position_to_row(p) for p in localized_positions]
n_failed = sum(1 for r in rows if r is None)
rows = [r for r in rows if r is not None]
results_df = pd.DataFrame(rows)

print(f"  Localization attempts:  {len(localized_positions)}")
print(f"  Valid (finite coords):  {len(results_df)}")
print(f"  Failed/discarded:       {n_failed}")

if results_df.empty:
    raise SystemExit("All localizations failed the validity check.")

# ==========================================
# 6. COMPARE WITH THE KNOWN SPEAKER POSITION (the host ARU)
# ==========================================
def _first_file(files_json):
    return os.path.basename(json.loads(files_json)[0])

def parse_host(files_json):
    m = re.search(r"_host([A-Z]\d+)_", _first_file(files_json))
    return m.group(1) if m else None

def parse_event(files_json):
    m = re.match(r"^(OKLG-\d+)-[A-Z]\d+_(.*)\.wav$", _first_file(files_json), flags=re.IGNORECASE)
    return f"{m.group(1)}_{m.group(2)}" if m else None

results_df['event'] = results_df['receiver_files'].apply(parse_event)
results_df['host'] = results_df['receiver_files'].apply(parse_host)
results_df['host_x'] = results_df['host'].map(grid_coords['x'])
results_df['host_y'] = results_df['host'].map(grid_coords['y'])
results_df['error_xy_m'] = np.hypot(results_df['pred_x'] - results_df['host_x'],
                                    results_df['pred_y'] - results_df['host_y'])

results_df.to_csv(unfiltered_path, index=False)
print(f"  Saved to: {unfiltered_path}\n")

print("Distance from estimated position to the speaker (host ARU), in metres:")
print(results_df['error_xy_m'].describe().round(1).to_string())
print("\nBy event (median error, number of localizations):")
print(results_df.groupby('event')['error_xy_m'].agg(['median', 'count']).round(1).to_string())

print("=" * 50)
print("Run the interactive filter script to review plots")
print("and choose quality thresholds:")
print("  python filter_localizations.py")
print("=" * 50)

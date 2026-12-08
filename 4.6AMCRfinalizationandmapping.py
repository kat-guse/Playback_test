# Creates final data products and visualizations
# First, it checks the HawkEars score distribution, then loads confirmed positions, 
# prints coordinate statistics and quality metrics, creates a csv, and an interactive html map.
import pandas as pd
import numpy as np
import shelve
import json
import os
import re
import folium
from pyproj import Transformer
from opensoundscape import Audio

# CLASS DEFINITION
# ==========================================
class CsvPositionEstimate:
    def __init__(self, row):
        self.class_name      = row["class_name"]
        self.start_timestamp = row["start_timestamp"]
        self.duration        = float(row["duration"])
        self.mean_residual   = float(row["mean_residual"])
        self.residual_rms    = float(row["residual_rms"])
        self.mean_cc_max     = float(row["mean_cc_max"])
        self.location_estimate = np.array([row["pred_x"], row["pred_y"], row["pred_z"]])
        self.receiver_files              = json.loads(row["receiver_files"])
        self.receiver_locations          = np.array(json.loads(row["receiver_locations"]))
        self.receiver_start_time_offsets = np.array(json.loads(row["receiver_start_time_offsets"]))
        self.tdoas                       = np.array(json.loads(row["tdoas"]))
        self.cc_maxs                     = np.array(json.loads(row["cc_maxs"]))
        self.distance_residuals          = np.array(json.loads(row["distance_residuals"]))

shelf_path = '/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/LocalizationTest/amcr_confirmed.out'
scores_path = '/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/LocalizationTest/minspec_output/hawkears_scores.csv'
output_csv = '/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/LocalizationTest/amcr_confirmed_locations.csv'
output_html = '/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/LocalizationTest/amcr_map.html'
df_arus_all = pd.read_csv('/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/RTK_Coordinates - BC Alberts (EPSG-2955).csv')

# ==========================================
# 1. CHECK HAWKEARS SCORE DISTRIBUTION
# ==========================================
print("=" * 50)
print("HawkEars Score Distribution")
print("=" * 50)
scores = pd.read_csv(scores_path)
weml_col = [c for c in scores.columns if 'American Crow' in c][0]
print(scores[weml_col].describe())
print(scores[['file', weml_col]].round(3).to_string(index=False))
print()

# ==========================================
# 2. LOAD CONFIRMED POSITIONS
# ==========================================
with shelve.open(shelf_path, 'r') as db:
    positions = db['position_estimates']

print("=" * 50)
print(f"Confirmed Positions: {len(positions)}")
print("=" * 50)

# ==========================================
# 3. COORDINATE STATISTICS (UTM)
# ==========================================
coords = [(p.location_estimate[0], p.location_estimate[1], p.location_estimate[2]) for p in positions]
df_utm = pd.DataFrame(coords, columns=['x', 'y', 'z'])
print("\nUTM Coordinates:")
print(df_utm.describe())

# ==========================================
# 4. QUALITY METRICS
# ==========================================
residuals = [p.residual_rms for p in positions]
cc_maxs = [p.mean_cc_max for p in positions]
print("\nQuality Metrics:")
print(f"  RMS residual: min={min(residuals):.2f}, median={np.median(residuals):.2f}, max={max(residuals):.2f}")
print(f"  CC max:       min={min(cc_maxs):.3f}, median={np.median(cc_maxs):.3f}, max={max(cc_maxs):.3f}")
print()

# ==========================================
# 4b. FIND THE SPEAKER (HOST ARU) FOR EACH POSITION
# ==========================================
GRID = 'OKLG-8'
df_arus_grid = df_arus_all[df_arus_all['localization_grid'] == GRID].copy()
df_arus_grid['device'] = df_arus_grid['device_id'].str.split('-').str[-1]
df_arus_grid = df_arus_grid.drop_duplicates('device', keep='first')
aru_xy = df_arus_grid.set_index('device')[['ground_truth_easting', 'ground_truth_northing']]

def first_file(p):
    return os.path.basename(p.receiver_files[0])

def host_of(p):
    m = re.search(r"_host([A-Z]\d+)_", first_file(p))
    return m.group(1) if m else None

def event_of(p):
    m = re.match(r"^(OKLG-\d+)-[A-Z]\d+_(.*)\.wav$", first_file(p), flags=re.IGNORECASE)
    return f"{m.group(1)}_{m.group(2)}" if m else None

# ==========================================
# 5. EXPORT TO CSV
# ==========================================
export_data = []
for p in positions:
    host = host_of(p)
    hx = hy = np.nan
    if host in aru_xy.index:
        hx = aru_xy.loc[host, 'ground_truth_easting']
        hy = aru_xy.loc[host, 'ground_truth_northing']
    export_data.append({
        'event': event_of(p),
        'host': host,
        'timestamp': p.start_timestamp,
        'x': p.location_estimate[0],
        'y': p.location_estimate[1],
        'z': p.location_estimate[2],
        'host_x': hx,
        'host_y': hy,
        'error_xy_m': float(np.hypot(p.location_estimate[0] - hx, p.location_estimate[1] - hy)),
        'residual_rms': p.residual_rms,
        'mean_cc_max': p.mean_cc_max
    })

df_pos = pd.DataFrame(export_data)
df_pos.to_csv(output_csv, index=False)
print(f"✓ CSV exported to: {output_csv}")
print("\nDistance from each position to its speaker (m):")
print(df_pos['error_xy_m'].describe().round(2).to_string())

# ==========================================
# 6. CREATE INTERACTIVE MAP
# ==========================================
print("\nCreating interactive HTML map...")

# Load ARU coordinates
df_arus_all = pd.read_csv('/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/RTK_Coordinates - BC Alberts (EPSG-2955).csv')
df_arus = df_arus_all[df_arus_all['localization_grid'] == 'OKLG-8'].copy()

# Convert UTM to lat/lon for bird positions
transformer = Transformer.from_crs("EPSG:2955", "EPSG:4326", always_xy=True)

map_coords = []
for p in positions:
    x, y, z = p.location_estimate[0], p.location_estimate[1], p.location_estimate[2]
    lon, lat = transformer.transform(x, y)
    map_coords.append({
        'lat': lat,
        'lon': lon,
        'z': z,
        'timestamp': str(p.start_timestamp),
        'residual_rms': p.residual_rms,
        'mean_cc_max': p.mean_cc_max
    })

df_map = pd.DataFrame(map_coords)
df_map['error_xy_m'] = df_pos['error_xy_m'].values

# Transform ARU locations
df_arus['longitude'], df_arus['latitude'] = transformer.transform(
    df_arus['ground_truth_easting'].values,
    df_arus['ground_truth_northing'].values
)

df_pos['lon'], df_pos['lat'] = transformer.transform(df_pos['x'].values, df_pos['y'].values)
df_pos['host_lon'], df_pos['host_lat'] = transformer.transform(df_pos['host_x'].values, df_pos['host_y'].values)

# Create map centered on bird detections
center_lat = df_map['lat'].median()
center_lon = df_map['lon'].median()

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=19,
    max_zoom=24,
    tiles=None
)

# Add satellite imagery layer
folium.TileLayer(
    tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attr='Esri',
    name='Satellite',
    overlay=False,
    max_native_zoom=17,
    max_zoom=24
).add_to(m)

# Add ARU locations (black microphone icons)
aru_group = folium.FeatureGroup(name="ARU Recorders")
for _, row in df_arus.iterrows():
    folium.Marker(
        location=[row['latitude'], row['longitude']],
        popup=f"<b>ARU Recorder</b><br>Grid: {row['localization_grid']}<br>Device: {row['device_id']}<br>Elevation: {row['orthometric_height']:.1f} m",
        icon=folium.Icon(color='black', icon='microphone', prefix='fa')
    ).add_to(aru_group)
aru_group.add_to(m)

# Add bird detections (orange circles)
bird_group = folium.FeatureGroup(name="American Crow Detections")
for _, row in df_map.iterrows():
    folium.CircleMarker(
        location=[row['lat'], row['lon']],
        radius=6,
        popup=f"""
        <b>American Crow</b><br>
        Time: {row['timestamp']}<br>
        Error to speaker: {row['error_xy_m']:.2f} m<br>
        Elevation: {row['z']:.1f} m<br>
        RMS Error: {row['residual_rms']:.2f} m<br>
        CC Score: {row['mean_cc_max']:.3f}
        """,
        color='red',
        fill=True,
        fillColor='orange',
        fillOpacity=0.7,
        weight=2
    ).add_to(bird_group)
bird_group.add_to(m)


# Speakers (host ARU of each playback)
speaker_group = folium.FeatureGroup(name="Speaker (host ARU)")
for (event, host), g in df_pos.dropna(subset=['host_x']).groupby(['event', 'host']):
    folium.Marker(
        location=[g['host_lat'].iloc[0], g['host_lon'].iloc[0]],
        popup=f"<b>Speaker</b><br>Host ARU: {host}<br>Playback: {event}<br>Estimates: {len(g)}",
        tooltip=f"Speaker {host}",
        icon=folium.Icon(color='red', icon='volume-up', prefix='fa')
    ).add_to(speaker_group)
speaker_group.add_to(m)

# Lines from each estimated position to its speaker
line_group = folium.FeatureGroup(name="Error lines (estimate to speaker)")
for _, r in df_pos.dropna(subset=['host_x']).iterrows():
    folium.PolyLine([[r['lat'], r['lon']], [r['host_lat'], r['host_lon']]],
                color='yellow', weight=4, opacity=0.9,
                tooltip=f"{r['error_xy_m']:.2f} m").add_to(line_group)
line_group.add_to(m)

# Add layer control to toggle ARUs and birds on/off
folium.LayerControl().add_to(m)

m.save(output_html)
print(f"✓ Map saved to: {output_html}")
print(f"\nAll outputs complete!")

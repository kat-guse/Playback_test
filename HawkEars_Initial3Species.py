#importing packages currently installed in the venv
import bioacoustics_model_zoo as bmz
import opensoundscape as ocs
from opensoundscape.audio import Audio
import torch
import pandas as pd
import os, glob, inspect

# TO USE BEASTMASTER COMPUTER CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
device = torch.device('cpu')
print(f"Using device: {device}")

"""
Phase 1: Run ALL clips in CLIPS2 through HawkEars, keeping only 3 target species,
and format the output for the validation app.
"""

#directory
audio_directory = "/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/CLIPS2/"
output_directory = "/media/UofA/BU_Work/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/HawkEarsInitial/"
os.makedirs(output_directory, exist_ok=True)

# species to keep (must match HawkEars class names exactly)
target_species = ['American Robin', 'American Crow', 'Yellow Warbler']

# per-species confidence thresholds (start low, tune after checking validated detections)
thresholds = {
    'American Robin': 0.05,
    'American Crow': 0.05,
    'Yellow Warbler': 0.05,
}

# find ALL audio files under CLIPS2 (any subfolder)
audio_exts = ('.wav', '.flac', '.mp3', '.ogg')
audio_files = []
for root, _, files in os.walk(audio_directory):
    for f in files:
        if f.lower().endswith(audio_exts) and not f.startswith('._'):  # skip macOS ._ junk files
            audio_files.append(os.path.join(root, f))

audio_files = sorted(set(audio_files))
print(f"Unique files total: {len(audio_files)}")

if not audio_files:
    print("No audio files found in the specified directory.")
    raise SystemExit

def run_prediction_and_save(model_name, audio_files, output_dir):
    print(f"\n--- Running predictions with {model_name} ---")
    model = getattr(bmz, model_name)()
    model.to(device)

    # fail early if a species name doesn't match the model's classes
    missing = [s for s in target_species if s not in model.classes]
    if missing:
        raise ValueError(
            f"Not found in model classes: {missing}\n"
            f"Check spelling against model.classes, e.g. "
            f"{[c for c in model.classes if 'Robin' in c or 'Crow' in c or 'Warbler' in c][:20]}"
        )

    print(f"Analyzing {len(audio_files)} files...")
    scores = model.predict(
        audio_files,
        activation_layer='sigmoid',
        overlap_fraction=0.5,
        batch_size=32,
        num_workers=16,
    )

    # keep only the 3 target species
    scores = scores[target_species]

    output_csv = os.path.join(output_dir, f"{model_name.lower()}_detections.csv")
    scores.to_csv(output_csv, index=True)
    print(f"Raw detection scores saved to {output_csv}")
    return scores, output_csv

def format_for_validator(scores_df, output_dir):
    df = scores_df.reset_index()
    if 'file' not in df.columns and 'Unnamed: 0' in df.columns:
        df = df.rename(columns={'Unnamed: 0': 'file'})

    # strip directory path for portability
    df['filename'] = df['file'].apply(lambda x: os.path.basename(str(x)))

    df = df.rename(columns={'clip_start_s': 'start_time', 'clip_end_s': 'end_time'})

    # wide -> long
    long_df = df.melt(
        id_vars=['filename', 'start_time', 'end_time'],
        value_vars=target_species,
        var_name='class_name',
        value_name='score'
    )

    long_df['score'] = pd.to_numeric(long_df['score'], errors='coerce')
    long_df = long_df.dropna(subset=['score'])

    # per-species threshold
    long_df = long_df[long_df['score'] >= long_df['class_name'].map(thresholds)].copy()

    long_df['class_code'] = long_df['class_name']
    long_df = long_df[['filename', 'start_time', 'end_time', 'class_name', 'class_code', 'score']]

    output_csv = os.path.join(output_dir, "HawkEars_labels1.csv")
    long_df.to_csv(output_csv, index=False)

    print(f"Validator-ready CSV written to: {output_csv}")
    print(f"Total detections: {len(long_df)}")
    print(long_df['class_name'].value_counts())
    return long_df


# --- Main workflow execution ---
scores_hawkears, _ = run_prediction_and_save('HawkEars', audio_files, output_directory)
validator_df = format_for_validator(scores_hawkears, output_directory)

print("\n--- Final Verification ---")
print("First 5 filenames in output:")
print(validator_df['filename'].head().to_list())
print("\nAll model pipelines completed!")

import librosa
import numpy as np
import pandas as pd
import os
from datetime import datetime

DATASET_PATH = "data/sleep_dataset.csv"


# -------------------------------------------------
# FEATURE EXTRACTION (LOGIC SAME + SAFE MFCC SAVING)
# -------------------------------------------------
def extract_features(audio_path, sr=22050, duration=30):
    y, _ = librosa.load(audio_path, sr=sr, duration=duration)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    mfcc_mean = np.mean(mfcc, axis=1)

    # ---------- SAVE MFCC DATASET ----------
    os.makedirs("data", exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audio_file": os.path.basename(audio_path)
    }

    # Add MFCC columns
    for i, val in enumerate(mfcc_mean):
        row[f"mfcc_{i+1}"] = val

    df = pd.DataFrame([row])

    if os.path.exists(DATASET_PATH):
        df.to_csv(DATASET_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(DATASET_PATH, index=False)

    return mfcc_mean


# -------------------------------------------------
# BABY AUDIO STATE DETECTION (UNCHANGED)
# -------------------------------------------------
def classify_baby_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=None)

    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    if rms > 0.06 and zcr > 0.18:
        return "Crying"

    return "Quiet"


# -------------------------------------------------
# SLEEP AUDIO VALIDATION (UNCHANGED)
# -------------------------------------------------
def is_sleep_audio(audio_path):
    """
    Accepts:
    - Snoring
    - Breathing
    - Low background noise

    Rejects:
    - Talking
    - Music
    """

    y, sr = librosa.load(audio_path, sr=None)

    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    # Reject only clear speech / music
    if rms > 0.08 and zcr > 0.2:
        return False

    return True

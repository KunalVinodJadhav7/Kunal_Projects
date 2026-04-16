"""
ml_engine/feature_engineer.py
────────────
Takes raw Accelerometer + Gyroscope CSVs (columns: time, seconds_elapsed, z, y, x)
and extracts the UCI HAR-style feature vector using a sliding window approach.

PREPROCESSING PIPELINE (matches UCI HAR protocol):
  • Input data assumed at ~100 Hz (phone/wearable sensors)
  • Step 1 – Low-pass Butterworth filter  (cutoff = 25 Hz) to remove high-freq noise
  • Step 2 – Downsample by factor 2  → effective rate = 50 Hz
  • Step 3 – 128-sample sliding window  → 2.56 sec per window  (identical to UCI HAR)

The output DataFrame is aligned to the trained model's feature_columns.pkl.
"""

import numpy as np
import pandas as pd
from scipy.fft import fft
from scipy.signal import butter, filtfilt
from scipy.linalg import norm
import joblib
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor

# ─── CONFIG ───────────────
# The reference sample rate for the UCI HAR models is exactly 50 Hz.
# 128 samples × (1/50 Hz) = 2.56 sec per window.
TARGET_HZ     = 50       # fixed target for inference
LPF_CUTOFF_HZ = 20       # low-pass filter cutoff (Hz) for noise/aliasing (UCI HAR standard)
WINDOW_SIZE   = 128      # samples per window  (~2.56 sec at 50 Hz)
OVERLAP       = 64       # 50% overlap  (stride = 64 samples)
MODELS_DIR    = os.path.join(os.path.dirname(__file__), '..', 'models')

ACTIVITY_LABELS = {
    0: 'WALKING',
    1: 'WALKING_UPSTAIRS',
    2: 'WALKING_DOWNSTAIRS',
    3: 'SITTING',
    4: 'STANDING',
    5: 'LAYING',
}

# ─── INTELLIGENT BROKER ─────────────

class AdaptiveThresholder:
    """Computes thresholds that adapt to current signal noise."""
    def __init__(self, k=1.5, window=10):
        self.k = k
        self.window = window
        self.history = []

    def get_threshold(self, current_val):
        self.history.append(current_val)
        if len(self.history) > self.window:
            self.history.pop(0)
        
        mu = np.mean(self.history)
        sigma = np.std(self.history)
        return mu + (self.k * sigma) if sigma > 0.05 else 0.15

class TemplateMatcher:
    """Autonomous node that matches windows by std/mean to skip ML inference."""
    def __init__(self, tolerance=0.05):
        self.tolerance = tolerance
        self.cache = [] # List of {stats: dict, label: str}

    def find_match(self, stats):
        for entry in self.cache:
            match = True
            for key, val in stats.items():
                if abs(val - entry['stats'][key]) > self.tolerance:
                    match = False
                    break
            if match:
                return entry['label']
        return None

    def store(self, stats, label):
        if len(self.cache) > 50: self.cache.pop(0)
        self.cache.append({'stats': stats, 'label': label})

# Load activity profiles for distance validation
PROFILES_PATH = os.path.join(MODELS_DIR, 'activity_profiles.json')
ACTIVITY_PROFILES = {}
if os.path.exists(PROFILES_PATH):
    with open(PROFILES_PATH, 'r') as f:
        ACTIVITY_PROFILES = json.load(f)

TOP_FEATURES = []
if os.path.exists('top_features.csv'):
    TOP_FEATURES = pd.read_csv('top_features.csv')['Feature'].tolist()

# ─── PARSING ──────────────

def parse_csv(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Normalise a raw sensor CSV to columns: seconds_elapsed, x, y, z.
    Handles both tab and comma separated inputs.
    prefix: 'acc' or 'gyro'
    """
    df.columns = [c.strip().lower() for c in df.columns]

    required = {'seconds_elapsed', 'x', 'y', 'z'}
    if not required.issubset(set(df.columns)):
        raise ValueError(
            f"CSV must contain columns: time, seconds_elapsed, z, y, x  "
            f"(found: {list(df.columns)})"
        )
    return df[['seconds_elapsed', 'x', 'y', 'z']].astype(float).reset_index(drop=True)


# ─── PREPROCESSING ─────────────────────────────────────────────────────────────

def _butter_lowpass(cutoff_hz: float, fs_hz: float, order: int = 4) -> tuple:
    """
    Design a Butterworth low-pass filter.
    Returns (b, a) IIR coefficients.
    """
    nyq = 0.5 * fs_hz
    normal_cutoff = cutoff_hz / nyq          # normalised to [0, 1]
    if normal_cutoff >= 1.0:
        raise ValueError(
            f"Low-pass cutoff {cutoff_hz} Hz must be less than Nyquist "
            f"({nyq:.1f} Hz) for fs={fs_hz} Hz."
        )
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def apply_lowpass_filter(df: pd.DataFrame, cutoff_hz: float = LPF_CUTOFF_HZ,
                         fs_hz: float = TARGET_HZ) -> pd.DataFrame:
    """
    Apply a zero-phase Butterworth low-pass filter (filtfilt) to the x, y, z
    axes of a sensor DataFrame.  The seconds_elapsed column is unchanged.

    filtfilt applies the filter forward and backward, giving zero phase
    distortion — critical for preserving timing of peaks and events.

    Args:
        df          : sensor DataFrame with columns [seconds_elapsed, x, y, z]
        cutoff_hz   : filter cutoff frequency in Hz  (default 25 Hz)
        fs_hz       : input sample rate in Hz         (default 50 Hz)
    Returns:
        Filtered DataFrame (same shape, same index).
    """
    b, a = _butter_lowpass(cutoff_hz, fs_hz)
    filtered = df.copy()
    for ax in ('x', 'y', 'z'):
        # filtfilt needs at least padlen = 3*(max(len(a),len(b))-1) samples
        min_len = 3 * (max(len(a), len(b)) - 1) + 1
        if len(df) < min_len:
            raise ValueError(
                f"Signal too short for low-pass filtering. "
                f"Need ≥ {min_len} samples, got {len(df)}."
            )
        filtered[ax] = filtfilt(b, a, df[ax].values)
    return filtered


def downsample(df: pd.DataFrame, factor: int) -> pd.DataFrame:
    """Helper to take every N-th row."""
    return df.iloc[::factor].reset_index(drop=True)


def resample_to_50hz(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects the sampling rate from 'seconds_elapsed' and resamples
    the x, y, z axes to a perfectly uniform 50 Hz grid (20ms intervals).
    Uses linear interpolation (np.interp).
    """
    t_original = df['seconds_elapsed'].values
    if len(t_original) < 2:
        return df

    # target time grid: 0 to end_time, step 20ms
    t_new = np.arange(0, t_original[-1], 1.0 / TARGET_HZ)
    
    resampled = pd.DataFrame({'seconds_elapsed': t_new})
    for ax in ('x', 'y', 'z'):
        resampled[ax] = np.interp(t_new, t_original, df[ax].values)
    
    return resampled


def rotate_to_global_frame(accel_df: pd.DataFrame, gyro_df: pd.DataFrame) -> tuple:
    """
    Calculates the Gravity vector from accelerometer data using a very 
    low-pass filter (0.5 Hz) and rotates both signals into a 
    'Universal Vertical' frame where gravity is aligned with [0, 0, 1].
    
    This makes the features invariant to the device's physical orientation.
    """
    # 1. Isolate Gravity (Low-pass < 0.5 Hz)
    # Higher order is better here to separate gravity from movement
    b, a = butter(4, 0.5 / (TARGET_HZ / 2.0), btype='low')
    
    g_x = filtfilt(b, a, accel_df['x'].values)
    g_y = filtfilt(b, a, accel_df['y'].values)
    g_z = filtfilt(b, a, accel_df['z'].values)
    
    # 2. Per-window average gravity vector
    acc_rot = accel_df.copy()
    gyro_rot = gyro_df.copy()
    
    # We apply the rotation window-by-window or globally? 
    # Globally is safer for signal continuity. We take the median gravity.
    grav_vec = np.array([np.median(g_x), np.median(g_y), np.median(g_z)])
    grav_norm = norm(grav_vec)
    if grav_norm < 0.1: # safety check for zero data
        return accel_df, gyro_df
        
    unit_g = grav_vec / grav_norm
    
    # Destination vector (Universal Up)
    unit_z = np.array([0, 0, 1])
    
    # Rotation Matrix (Rodrigues' rotation formula)
    # Find rotation from unit_g to unit_z
    v = np.cross(unit_g, unit_z)
    s = norm(v)
    c = np.dot(unit_g, unit_z)
    
    if s < 1e-6: # already aligned or exactly anti-aligned
        if c < 0: # anti-aligned (upside down)
             # Rotate 180 deg around X
             R = np.array([[1,0,0],[0,-1,0],[0,0,-1]])
        else:
             return accel_df, gyro_df # already aligned
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s**2))

    # 3. Apply rotation to all samples
    acc_vals = acc_rot[['x', 'y', 'z']].values
    acc_rot[['x', 'y', 'z']] = (R @ acc_vals.T).T
    
    gyro_vals = gyro_rot[['x', 'y', 'z']].values
    gyro_rot[['x', 'y', 'z']] = (R @ gyro_vals.T).T
    
    return acc_rot, gyro_rot


# ─── SINGLE-SIGNAL FEATURES ────────────────

def _time_features(signal: np.ndarray, name: str) -> dict:
    """Extract time-domain statistics from a 1-D signal window."""
    feats = {}
    feats[f'{name}_mean']   = np.mean(signal)
    feats[f'{name}_std']    = np.std(signal)
    feats[f'{name}_mad']    = np.mean(np.abs(signal - np.mean(signal)))
    feats[f'{name}_max']    = np.max(signal)
    feats[f'{name}_min']    = np.min(signal)
    feats[f'{name}_energy'] = np.sum(signal ** 2) / len(signal)
    feats[f'{name}_iqr']    = np.percentile(signal, 75) - np.percentile(signal, 25)
    feats[f'{name}_entropy'] = _entropy(signal)
    return feats


def _freq_features(signal: np.ndarray, name: str) -> dict:
    """Extract frequency-domain statistics via FFT."""
    feats = {}
    fft_vals = np.abs(fft(signal))[:len(signal) // 2]   # one-sided spectrum
    feats[f'{name}_fmean']   = np.mean(fft_vals)
    feats[f'{name}_fstd']    = np.std(fft_vals)
    feats[f'{name}_fenergy'] = np.sum(fft_vals ** 2) / len(fft_vals)
    feats[f'{name}_fentropy'] = _entropy(fft_vals + 1e-10)
    feats[f'{name}_fmax']    = np.max(fft_vals)
    feats[f'{name}_fskew']   = float(pd.Series(fft_vals).skew())
    return feats


def _entropy(signal: np.ndarray, bins: int = 16) -> float:
    """Approximate Shannon entropy via histogram binning."""
    hist, _ = np.histogram(signal, bins=bins, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log(hist + 1e-10)))


# ─── WINDOW FEATURE VECTOR 

def extract_window_features(acc_w: pd.DataFrame, gyro_w: pd.DataFrame) -> dict:
    """Extract the full feature vector for one sliding window."""
    feats = {}

    axes = ['x', 'y', 'z']

    # Accelerometer — time & frequency
    for ax in axes:
        sig = acc_w[ax].values
        feats.update(_time_features(sig,  f'tBodyAcc_{ax}'))
        feats.update(_freq_features(sig,  f'fBodyAcc_{ax}'))

    # Gyroscope — time & frequency
    for ax in axes:
        sig = gyro_w[ax].values
        feats.update(_time_features(sig,  f'tBodyGyro_{ax}'))
        feats.update(_freq_features(sig,  f'fBodyGyro_{ax}'))

    # Jerk signals (first derivative of accelerometer)
    for ax in axes:
        sig  = acc_w[ax].values
        jerk = np.diff(sig, prepend=sig[0])
        feats.update(_time_features(jerk, f'tBodyAccJerk_{ax}'))
        feats.update(_freq_features(jerk, f'fBodyAccJerk_{ax}'))

    # Jerk signals (first derivative of gyroscope)
    for ax in axes:
        sig  = gyro_w[ax].values
        jerk = np.diff(sig, prepend=sig[0])
        feats.update(_time_features(jerk, f'tBodyGyroJerk_{ax}'))
        feats.update(_freq_features(jerk, f'fBodyGyroJerk_{ax}'))

    # Gravity component (low-pass: rolling mean over long window)
    for ax in axes:
        sig  = acc_w[ax].values
        grav = pd.Series(sig).rolling(window=20, min_periods=1).mean().values
        feats.update(_time_features(grav, f'tGravityAcc_{ax}'))

    # Magnitude signals: sqrt(x²+y²+z²)
    mag_pairs = [
        ('tBodyAccMag',     acc_w,  False),
        ('tBodyGyroMag',    gyro_w, False),
    ]
    for name, src, _is_freq in mag_pairs:
        mag = np.sqrt(src['x'].values**2 + src['y'].values**2 + src['z'].values**2)
        feats.update(_time_features(mag, name))
        feats.update(_freq_features(mag, "f" + name[1:]))  # fBodyAccMag / fBodyGyroMag

    # Angle between gravity mean and signal mean (body tilt)
    g_mean = np.array([
        acc_w['x'].mean(), acc_w['y'].mean(), acc_w['z'].mean()
    ])
    g_norm = np.linalg.norm(g_mean) + 1e-10
    feats['angleX_gravityMean'] = float(np.arctan2(g_mean[0], g_norm))
    feats['angleY_gravityMean'] = float(np.arctan2(g_mean[1], g_norm))
    feats['angleZ_gravityMean'] = float(np.arctan2(g_mean[2], g_norm))

    return feats


# ─── SLIDING WINDOW PIPELINE ───────────────

def engineer_features(accel_df: pd.DataFrame, gyro_df: pd.DataFrame):
    """
    Full pipeline:
      1. Parse & validate both CSVs
      2. Dynamic 50Hz Resampling (detect raw Hz → linear interp to 50Hz)
      3. Global Frame Rotation (Gravity alignment to Z-axis)
      4. Low-pass filter at 25 Hz (Noise removal)
      5. Slide 128-sample window (2.56 s per window)
      6. Extract UCI HAR-style feature vectors
    """
    acc  = parse_csv(accel_df, 'acc')
    gyro = parse_csv(gyro_df,  'gyro')

    # ── Step 1: Align raw lengths & calculate Hz ──
    n_raw = min(len(acc), len(gyro))
    if n_raw < 20: 
         raise ValueError("Insufficient data for signal processing (need ≥ 20 samples).")
         
    acc  = acc.iloc[:n_raw].reset_index(drop=True)
    gyro = gyro.iloc[:n_raw].reset_index(drop=True)
    
    # Estimate raw frequency for diagnostics
    dt = np.mean(np.diff(acc['seconds_elapsed'].values))
    raw_hz = 1.0 / dt if dt > 0 else 0

    # ── Step 2: Dynamic 50Hz Resampling ───────────────────────────────────────
    # This solves the 'time mismatch' bug for any input Hz (30Hz, 60Hz, 100Hz).
    acc  = resample_to_50hz(acc)
    gyro = resample_to_50hz(gyro)

    # ── Step 3: Global Frame Rotation ─────────────────────────────────────────
    # Aligns gravity to Z-axis to handle phone orientation issues.
    acc, gyro = rotate_to_global_frame(acc, gyro)

    # ── Step 4: Low-pass filter at 25 Hz ──────────────────────────────────────
    # Anti-aliasing / Noise removal. Applied at 50Hz resampled rate.
    try:
        acc  = apply_lowpass_filter(acc,  cutoff_hz=LPF_CUTOFF_HZ, fs_hz=TARGET_HZ)
        gyro = apply_lowpass_filter(gyro, cutoff_hz=LPF_CUTOFF_HZ, fs_hz=TARGET_HZ)
    except ValueError as e:
        raise ValueError(f"Low-pass filter failed: {e}")

    # ── Step 5: Final Check & Windowing ──
    n = len(acc)
    if n < WINDOW_SIZE:
        raise ValueError(
            f"Not enough data after resampling to 50Hz. "
            f"Need {WINDOW_SIZE} samples (2.56s), but recording was only {n/TARGET_HZ:.2f}s "
            f"(Detected raw input rate: {raw_hz:.1f}Hz)."
        )

    rows = []
    window_metadata = []
    start = 0
    window_idx = 0
    prev_features = None
    
    # Adaptive Intelligent Nodes
    thresholder = AdaptiveThresholder()
    matcher = TemplateMatcher()

    while start + WINDOW_SIZE <= n:
        acc_w  = acc.iloc[start : start + WINDOW_SIZE]
        gyro_w = gyro.iloc[start : start + WINDOW_SIZE]
        
        # 1. Compute Base Window Stats (Mean/Std)
        # Tracking STD for mapping as requested
        stats = {
            'acc_mag_mean': np.sqrt(acc_w['x'].mean()**2 + acc_w['y'].mean()**2 + acc_w['z'].mean()**2),
            'acc_mag_std':  np.sqrt(acc_w['x'].std()**2 + acc_w['y'].std()**2 + acc_w['z'].std()**2),
            'gyro_mag_std': np.sqrt(gyro_w['x'].std()**2 + gyro_w['y'].std()**2 + gyro_w['z'].std()**2)
        }
        
        # 2. Template Matcher Check (Matches current window to previously seen ones)
        cached_label = matcher.find_match(stats)
        
        # 3. Extract Full Window Features
        feats = extract_window_features(acc_w, gyro_w)

        # 4. Sudden Event Detection (Compute-Aware Gating)
        mag_std = feats.get('tBodyAccMag_std', 0)
        jerk_energy = feats.get('tBodyAccJerk_x_energy', 0) + feats.get('tBodyAccJerk_y_energy', 0) + feats.get('tBodyAccJerk_z_energy', 0)
        is_sudden_event = bool((mag_std > 0.8) or (jerk_energy > 5.0))

        # 5. Redundancy Check (Adaptive Thresholding)
        skip_window = False
        if prev_features is not None and not is_sudden_event:
            distX = feats.get('tBodyAcc_x_mean', 0) - prev_features.get('tBodyAcc_x_mean', 0)
            distY = feats.get('tBodyAcc_y_mean', 0) - prev_features.get('tBodyAcc_y_mean', 0)
            distZ = feats.get('tBodyAcc_z_mean', 0) - prev_features.get('tBodyAcc_z_mean', 0)
            euclidean_dist = np.sqrt(distX**2 + distY**2 + distZ**2)
            
            # Use adaptive threshold instead of fixed 0.15
            adaptive_t = thresholder.get_threshold(euclidean_dist)
            if euclidean_dist < adaptive_t:
                skip_window = True

        if skip_window:
            window_metadata.append({
                'window_index': window_idx,
                'status': 'skipped',
                'is_sudden_event': False,
                'window_std': stats['acc_mag_std']
            })
        else:
            rows.append(feats)
            window_metadata.append({
                'window_index': window_idx,
                'status': 'processed',
                'is_sudden_event': is_sudden_event,
                'feature_row_idx': len(rows) - 1,
                'matched_label': cached_label, # If found, we can skip heavy inference downstream
                'window_std': stats['acc_mag_std'],
                'window_mean': stats['acc_mag_mean']
            })
            if not is_sudden_event:
                prev_features = feats
            else:
                prev_features = None

        start += OVERLAP
        window_idx += 1

    # Guard: if every window was skipped, rows will be empty → crash downstream
    if not rows:
        raise ValueError(
            "All windows were marked as redundant and skipped. "
            "Please upload a longer or more varied sensor recording "
            "(at least a few seconds of changing activity)."
        )

    feature_df = pd.DataFrame(rows)

    # ── Align to trained model's expected feature columns ──
    cols_path = os.path.join(MODELS_DIR, 'feature_columns.pkl')
    if os.path.exists(cols_path):
        expected_cols = joblib.load(cols_path)
        # Add missing cols efficiently using pd.concat to avoid DataFrame fragmentation
        missing_cols = [col for col in expected_cols if col not in feature_df.columns]
        if missing_cols:
            missing_df = pd.DataFrame(0.0, index=feature_df.index, columns=missing_cols)
            feature_df = pd.concat([feature_df, missing_df], axis=1)
        
        feature_df = feature_df[expected_cols]

    return feature_df, window_metadata


# ─── PREDICTION PIPELINE ──

def predict_from_csvs(accel_df: pd.DataFrame, gyro_df: pd.DataFrame) -> dict:
    """
    Intelligent Cascaded Prediction Pipeline with Parallel Validation.
    """
    feature_df, window_meta = engineer_features(accel_df, gyro_df)
    
    # Load core models
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    rf_model = joblib.load(os.path.join(MODELS_DIR, 'RandomForest.pkl'))
    svm_model = joblib.load(os.path.join(MODELS_DIR, 'SVM.pkl'))
    
    X = scaler.transform(feature_df)
    per_window = []
    
    print("\n[WINDOW DASHBOARD] Intelligent Autonomous Mapping Node (Active)")
    print("-" * 105)
    
    # SEPARATE VALIDATION THREAD POOL
    # This node simulates a separate service calculating profile distances and reliability status
    with ThreadPoolExecutor(max_workers=2) as executor:
        for meta in window_meta:
            w_idx = meta['window_index'] + 1
            t_start = time.perf_counter()
            
            if meta['status'] == 'skipped':
                per_window.append({'window': w_idx, 'status': 'skipped', 'activity': 'Skipped (Redundant)'})
                continue

            # 1. Autonomous Matching Check
            if meta.get('matched_label'):
                pred_label = int(meta['matched_label'])
                conf = 1.0
                node = "Autonomous Node (Match)"
            else:
                # 2. Cascaded Inference
                row_idx = meta['feature_row_idx']
                row = X[row_idx].reshape(1, -1)
                
                rf_probas = rf_model.predict_proba(row)[0]
                conf = np.max(rf_probas)
                pred_label = int(np.argmax(rf_probas))
                node = "Compute Node (Fast/RF)"
                
                if conf < 0.65:
                    svm_probas = svm_model.predict_proba(row)[0]
                    conf = np.max(svm_probas)
                    pred_label = int(np.argmax(svm_probas))
                    node = "Compute Node (Heavy/SVM)"

            # 3. STATISTICAL VALIDATION ASYNC (Separate Thread)
            p_label = ACTIVITY_LABELS[pred_label]
            row_feats = feature_df.iloc[meta['feature_row_idx']] if 'feature_row_idx' in meta else None
            
            def run_validation(label_name, feats, confidence):
                dist = 0.0
                status = "Normal"
                if label_name in ACTIVITY_PROFILES and feats is not None:
                    profile = ACTIVITY_PROFILES[label_name]
                    dist_sq = 0
                    for feat in TOP_FEATURES:
                        if feat in feats:
                            val = (feats[feat] - profile['mean'][feat]) / (profile['std'][feat] + 1e-6)
                            dist_sq += val**2
                    dist = np.sqrt(dist_sq)
                    if dist > 3.5: status = "Suspicious"
                    if confidence < 0.6 and dist > 4.5: status = "REJECTED"
                return dist, status

            # Dispatch to Validation Node (Separate Thread)
            future = executor.submit(run_validation, p_label, row_feats, conf)
            profile_dist, val_status = future.result()

            latency = (time.perf_counter() - t_start) * 1000
            
            # Dashboard Log
            print(f"Window #{w_idx:03d} | Act: {p_label:18s} | Conf: {conf:.2f} | Dist: {profile_dist:4.1f} | Std: {meta['window_std']:.3f} | Node: {node:22s} | Status: {val_status:10s} | {latency:4.1f}ms")

            per_window.append({
            'status': 'processed',
            'label': pred_label,
            'activity': p_label,
            'confidence': float(conf),
            'profile_dist': float(profile_dist),
            'processing_status': status,
            'latency_ms': latency,
            'window_std': meta['window_std'],
            'is_sudden_event': meta.get('is_sudden_event', False)
        })

    # ── Activity Segmentation (Temporal Consistency) ──────────────────
    MIN_SEGMENT_WINDOWS = 2 
    processed_seq = [(w['label'], w['activity'], w['window']) for w in per_window if w['status'] == 'processed']
    segments = []
    
    if processed_seq:
        seg_label, seg_act, seg_start = processed_seq[0]
        seg_count, seg_end = 1, processed_seq[0][2]
        for label, act, win_num in processed_seq[1:]:
            if label == seg_label:
                seg_count += 1
                seg_end = win_num
            else:
                segments.append({'activity': seg_act, 'label': seg_label, 'start_win': seg_start, 'end_win': seg_end, 'win_count': seg_count})
                seg_label, seg_act, seg_start = label, act, win_num
                seg_count, seg_end = 1, win_num
        segments.append({'activity': seg_act, 'label': seg_label, 'start_win': seg_start, 'end_win': seg_end, 'win_count': seg_count})

        # Smoothing micro-blips
        while True:
            merged, cleaned, i = False, [], 0
            while i < len(segments):
                seg = segments[i]
                if seg['win_count'] < MIN_SEGMENT_WINDOWS and len(segments) > 1:
                    if cleaned:
                        cleaned[-1]['end_win'], cleaned[-1]['win_count'] = seg['end_win'], cleaned[-1]['win_count'] + seg['win_count']
                    elif i + 1 < len(segments):
                        segments[i+1]['start_win'], segments[i+1]['win_count'] = seg['start_win'], segments[i+1]['win_count'] + seg['win_count']
                    merged = True
                else: cleaned.append(seg)
                i += 1
            segments = cleaned
            if not merged: break

    # Summary Metrics
    processed_labels = [w['label'] for w in per_window if w['status'] == 'processed']
    dominant_label = Counter(processed_labels).most_common(1)[0][0] if processed_labels else -1
    final_activity = ' → '.join(s['activity'] for s in segments) if len(segments) > 1 else (segments[0]['activity'] if segments else 'Unknown')
    is_multi_activity = len(segments) > 1
    
    return {
        'final_label':       int(dominant_label),
        'final_activity':    final_activity,
        'activity_timeline': final_activity,
        'is_multi_activity': is_multi_activity,
        'activity_segments': segments,
        'total_windows':     len(per_window),
        'skipped_windows':   len([w for w in per_window if w['status'] == 'skipped']),
        'sudden_events':     len([w for w in per_window if w.get('is_sudden_event')]),
        'per_window':        per_window,
        'ensemble':          {}
    }

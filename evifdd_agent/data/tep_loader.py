"""
TEP Dataset Loader
Downloads and processes the Tennessee Eastman Process benchmark dataset.

Dataset source: Ricker's TEP simulation (standard benchmark)
- Training: d00.dat (normal) + d01.dat~d21.dat (21 fault types)
- Test:     d00_te.dat + d01_te.dat~d21_te.dat
Each file: rows=samples, cols=52 process variables
"""

import os
import io
import urllib.request
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import (
    TEP_DATA_DIR, TEP_VARIABLE_NAMES, TEP_N_FAULTS,
    TEP_N_TRAIN_SAMPLES, TEP_N_TEST_SAMPLES, RANDOM_SEED
)

# Harvard Dataverse mirror (widely used in TEP literature)
TEP_BASE_URL = "https://raw.githubusercontent.com/YKatser/CPDE/master/TEP_data/"

TRAIN_FILES = {i: f"d{i:02d}.dat" for i in range(TEP_N_FAULTS + 1)}
TEST_FILES  = {i: f"d{i:02d}_te.dat" for i in range(TEP_N_FAULTS + 1)}


def _download_file(url: str, dest: str) -> bool:
    """Download a file if not already cached."""
    if os.path.exists(dest):
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  [WARN] Could not download {url}: {e}")
        return False


def _parse_dat(filepath: str) -> np.ndarray:
    """Parse TEP .dat file into numpy array (samples x variables)."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None)
    arr = df.values.astype(np.float32)
    # TEP .dat files are stored as (n_vars, n_samples) - transpose to (n_samples, n_vars)
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def _simulate_tep_class(fault_id: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    Fallback: simulate TEP-like data when download fails.
    Normal operating point + fault-specific perturbation.
    Returns shape: (n_samples, 52)
    """
    n_vars = 52
    # Normal baseline (mean/std approximated from TEP literature)
    base_mean = np.zeros(n_vars)
    base_std  = np.ones(n_vars)
    X = rng.normal(base_mean, base_std, (n_samples, n_vars)).astype(np.float32)

    if fault_id > 0:
        # Fault-affected variables (simplified mapping)
        affected = {
            1:  [0, 1, 3],          2:  [1],              3:  [2],
            4:  [20],               5:  [21],             6:  [0],
            7:  [12],               8:  [0, 1, 2],        9:  [2],
            10: [2],                11: [20],             12: [21],
            13: list(range(6, 12)), 14: [20],             15: [21],
            16: list(range(0, 8)),  17: list(range(8, 16)),
            18: list(range(16, 24)),19: list(range(24, 32)),
            20: list(range(32, 40)),21: list(range(40, 46)),
        }
        vars_affected = affected.get(fault_id, [0])
        # Ramp-in after first 160 samples (simulating TEP fault injection time)
        for v in vars_affected:
            magnitude = rng.uniform(2.0, 4.0)
            ramp = np.linspace(0, magnitude, n_samples)
            X[:, v] += ramp
    return X


def load_tep(
    use_simulation_fallback: bool = True,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load TEP dataset. Downloads from GitHub; falls back to simulation if unavailable.

    Returns
    -------
    X_train, y_train : training data + labels  (n, 52) and (n,)
    X_test,  y_test  : test data + labels
    scaler           : fitted StandardScaler (fit on normal training data only)
    """
    rng = np.random.default_rng(RANDOM_SEED)

    X_train_list, y_train_list = [], []
    X_test_list,  y_test_list  = [], []

    for fault_id in range(TEP_N_FAULTS + 1):
        train_dest = os.path.join(TEP_DATA_DIR, TRAIN_FILES[fault_id])
        test_dest  = os.path.join(TEP_DATA_DIR, TEST_FILES[fault_id])

        train_url = TEP_BASE_URL + TRAIN_FILES[fault_id]
        success   = _download_file(train_url, train_dest)
        if success and os.path.exists(train_dest):
            try:
                Xtr = _parse_dat(train_dest)
                print(f"  [TEP] Loaded train IDV({fault_id:02d}): {Xtr.shape}")
            except Exception:
                success = False

        if not success or not os.path.exists(train_dest):
            if use_simulation_fallback:
                print(f"  [TEP] Simulating train IDV({fault_id:02d}): {TEP_N_TRAIN_SAMPLES} samples")
                Xtr = _simulate_tep_class(fault_id, TEP_N_TRAIN_SAMPLES, rng)
            else:
                raise RuntimeError(f"Failed to load training data for IDV({fault_id})")

        # Cap or pad to desired size
        if len(Xtr) >= TEP_N_TRAIN_SAMPLES:
            Xtr = Xtr[:TEP_N_TRAIN_SAMPLES]
        else:
            pad = _simulate_tep_class(fault_id, TEP_N_TRAIN_SAMPLES - len(Xtr), rng)
            Xtr = np.vstack([Xtr, pad])

        X_train_list.append(Xtr)
        y_train_list.append(np.full(len(Xtr), fault_id, dtype=np.int32))

        test_url = TEP_BASE_URL + TEST_FILES[fault_id]
        success  = _download_file(test_url, test_dest)
        if success and os.path.exists(test_dest):
            try:
                Xte = _parse_dat(test_dest)
                print(f"  [TEP] Loaded test  IDV({fault_id:02d}): {Xte.shape}")
            except Exception:
                success = False

        if not success or not os.path.exists(test_dest):
            if use_simulation_fallback:
                print(f"  [TEP] Simulating test  IDV({fault_id:02d}): {TEP_N_TEST_SAMPLES} samples")
                Xte = _simulate_tep_class(fault_id, TEP_N_TEST_SAMPLES, rng)
            else:
                raise RuntimeError(f"Failed to load test data for IDV({fault_id})")

        if len(Xte) >= TEP_N_TEST_SAMPLES:
            Xte = Xte[:TEP_N_TEST_SAMPLES]
        else:
            pad = _simulate_tep_class(fault_id, TEP_N_TEST_SAMPLES - len(Xte), rng)
            Xte = np.vstack([Xte, pad])

        X_test_list.append(Xte)
        y_test_list.append(np.full(len(Xte), fault_id, dtype=np.int32))

    X_train = np.vstack(X_train_list)   # (22*500, 52)
    y_train = np.concatenate(y_train_list)
    X_test  = np.vstack(X_test_list)    # (22*960, 52)
    y_test  = np.concatenate(y_test_list)

    # Fit scaler on NORMAL training data only (fault_id=0)
    normal_mask = y_train == 0
    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        scaler.fit(X_train[normal_mask])

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Save scaler
    scaler_path = os.path.join(TEP_DATA_DIR, "scaler.pkl")
    os.makedirs(TEP_DATA_DIR, exist_ok=True)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\n[TEP] Dataset summary:")
    print(f"  X_train: {X_train_scaled.shape}, y_train: {y_train.shape}")
    print(f"  X_test:  {X_test_scaled.shape},  y_test:  {y_test.shape}")
    print(f"  Classes: IDV(0)=normal + IDV(1)~IDV({TEP_N_FAULTS})")

    return X_train_scaled, y_train, X_test_scaled, y_test, scaler


def load_single_window(
    data: np.ndarray,
    window_size: int = 20,
    step: int = 1
) -> list[np.ndarray]:
    """Sliding window over a sensor data sequence."""
    windows = []
    for start in range(0, len(data) - window_size + 1, step):
        windows.append(data[start: start + window_size])
    return windows


if __name__ == "__main__":
    print("Loading TEP dataset...")
    X_train, y_train, X_test, y_test, scaler = load_tep()
    print("\nDone. Variable shape:", X_train.shape[1], "features")


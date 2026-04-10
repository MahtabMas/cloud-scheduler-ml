import random
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "Azure_Data2.csv"
OUT_PATH = BASE_DIR / "data" / "processed" / "jobs_clean.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── 1. Load ────────────────────────────────────────────────────────────────
print("=" * 50)
print("STEP 1: Loading raw data")
print("=" * 50)
df = pd.read_csv(RAW_PATH)
print(f"Rows loaded: {len(df):,}")

# ── 2. Compute duration and drop invalid rows ──────────────────────────────
print("\n" + "=" * 50)
print("STEP 2: Computing duration and dropping invalid rows")
print("=" * 50)
df['duration'] = df['endtime'] - df['starttime']
before = len(df)
df = df[df['duration'] > 0.0007]  # drop jobs shorter than ~1 minute
print(f"Dropped {before - len(df):,} jobs shorter than 1 minute")
print(f"Remaining rows: {len(df):,}")
print(df['duration'].describe().round(4))

# ── 3. Drop useless columns ────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 3: Dropping useless columns")
print("=" * 50)
cols_to_drop = ['vmTypeId', 'machineId', 'endtime', 'priority']
df = df.drop(columns=cols_to_drop)
print(f"Remaining columns: {list(df.columns)}")

# ── 4. Feature engineering ─────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4: Log transforming duration and engineering features")
print("=" * 50)
df['log_duration'] = np.log1p(df['duration'])  # log1p handles right skew
df['hour_of_day']  = (df['starttime'] % 1) * 24  # fraction of day × 24
df['day_of_trace'] = df['starttime'].astype(int)  # integer part = day number
print(df['log_duration'].describe().round(4))
print(f"hour_of_day range:  {df['hour_of_day'].min():.2f} → {df['hour_of_day'].max():.2f}")
print(f"day_of_trace range: {df['day_of_trace'].min()} → {df['day_of_trace'].max()}")

# ── 5. Train/test splits ───────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 5: Adding train/test splits")
print("=" * 50)

# sort by starttime: required for schedulers and temporal split
df = df.sort_values('starttime').reset_index(drop=True)

# temporal split: honest, mimics real online setting
split_point = df['starttime'].quantile(0.8)
df['split'] = df['starttime'].apply(
    lambda t: 'train' if t < split_point else 'test'
)
print(f"Temporal split point: day {split_point:.2f}")
print(f"  Train: {(df['split'] == 'train').sum():,} jobs")
print(f"  Test:  {(df['split'] == 'test').sum():,} jobs")

# random split: optimistic, for comparison with temporal split
random.seed(42)
indices = list(df.index)
random.shuffle(indices)
cutoff = int(len(indices) * 0.8)
df['random_split'] = 'test'
df.loc[indices[:cutoff], 'random_split'] = 'train'
print(f"\nRandom split (seed=42):")
print(f"  Train: {(df['random_split'] == 'train').sum():,} jobs")
print(f"  Test:  {(df['random_split'] == 'test').sum():,} jobs")

# ── 6. Save ────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 6: Saving clean data")
print("=" * 50)
final_cols = [
    'vmId', 'starttime',
    'core', 'memory', 'ssd', 'nic',
    'duration', 'log_duration',
    'hour_of_day', 'day_of_trace',
    'split', 'random_split',
]
df = df[final_cols]
df.to_csv(OUT_PATH, index=False)
print(f"Rows saved:    {len(df):,}")
print(f"Saved to:      {OUT_PATH}")
print("\n" + "=" * 50)
print("DATA CLEANING COMPLETE")
print("=" * 50)
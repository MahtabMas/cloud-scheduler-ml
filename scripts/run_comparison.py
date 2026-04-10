import sys
import pickle
import random
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scheduler.job import Job
from scheduler.first_fit import FirstFit
from scheduler.greedy import Greedy
from scheduler.ml_scheduler import MLScheduler, RandomScheduler
from evaluation.metrics import compute_opt, print_summary

CAPACITY   = [1.0, 1.0, 1.0, 1.0]
DATA_PATH  = BASE_DIR / "data" / "processed" / "jobs_clean.csv"
SPLIT_TYPE = "random"   # change to "temporal" to compare
MODEL_PATH = BASE_DIR / "models" / f"duration_model_{SPLIT_TYPE}.pkl"

# ── 1. Load ────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)
df        = pd.read_csv(DATA_PATH)
split_col = 'split' if SPLIT_TYPE == 'temporal' else 'random_split'
test_df   = df[df[split_col] == 'test'].copy()
test_df   = test_df.sort_values('starttime').reset_index(drop=True)
print(f"Total jobs:  {len(df):,}")
print(f"Split type:  {SPLIT_TYPE}")
print(f"Test jobs:   {len(test_df):,}")

# ── 2. Build Job objects ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Building Job objects")
print("=" * 60)
jobs = [
    Job(
        job_id   = int(row['vmId']),
        start    = row['starttime'],
        duration = row['duration'],
        size     = [row['core'], row['memory'], row['ssd'], row['nic']]
    )
    for _, row in test_df.iterrows()
]
print(f"Jobs built: {len(jobs):,}")
print(f"First job:  {jobs[0]}")
print(f"Last job:   {jobs[-1]}")

# ── 3. Load ML model ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Loading trained ML model")
print("=" * 60)
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
print(f"Model loaded: {type(model).__name__}")

# ── 4. Run First Fit ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Running First Fit")
print("=" * 60)
ff = FirstFit(capacity=CAPACITY)
for i, job in enumerate(jobs):
    ff.add_job(job)
    if (i + 1) % 5000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {ff}")

# ── 5. Run Greedy ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Running Greedy")
print("=" * 60)
gr = Greedy(capacity=CAPACITY)
for i, job in enumerate(jobs):
    gr.add_job(job)
    if (i + 1) % 5000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {gr}")

# ── 6. Run ML Greedy ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Running ML Greedy")
print("=" * 60)
ml = MLScheduler(capacity=CAPACITY, model=model)
for i, job in enumerate(jobs):
    ml.add_job(job)
    if (i + 1) % 5000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {ml}")
stats = ml.prediction_stats()
print(f"\nPrediction quality:")
print(f"  MAE:  {stats['mae_days']:.4f} days (~{stats['mae_hours']:.2f} hours)")
print(f"  RMSE: {stats['rmse_days']:.4f} days (~{stats['rmse_hours']:.2f} hours)")

# ── 6b. Run Random Scheduler ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6b: Running Random Scheduler (fair baseline)")
print("=" * 60)
mean_dur = df[df[split_col] == 'train']['duration'].mean()
std_dur  = df[df[split_col] == 'train']['duration'].std()
print(f"Random predictions: mean={mean_dur:.4f}, std={std_dur:.4f}")
random.seed(42)
rs = RandomScheduler(capacity=CAPACITY, mean_duration=mean_dur, std_duration=std_dur)
for i, job in enumerate(jobs):
    rs.add_job(job)
    if (i + 1) % 5000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {rs}")

# ── 7. Prediction bias analysis ────────────────────────────────────────────
print("\n" + "=" * 60)
print("PREDICTION BIAS ANALYSIS")
print("=" * 60)
true_d      = np.array(ml.true_durations)
pred_d      = np.array(ml.predicted_durations)
bias        = np.mean(pred_d - true_d)
pct_under   = np.mean(pred_d < true_d) * 100
median_true = np.median(true_d)
median_pred = np.median(pred_d)
print(f"Mean bias (pred - true): {bias:.4f} days ({bias*24:.2f} hours)")
print(f"Jobs underpredicted:     {pct_under:.1f}%")
print(f"Median true duration:    {median_true:.4f} days ({median_true*24:.2f} hours)")
print(f"Median predicted:        {median_pred:.4f} days ({median_pred*24:.2f} hours)")
print(f"Median ratio (pred/true):{median_pred/median_true:.4f}")

# ── 8. OPT lower bound ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Computing OPT lower bound")
print("=" * 60)
print("This may take a moment...")
opt = compute_opt(jobs, capacity=1.0)
print(f"OPT cost: {opt:.4f}")

# ── 9. Final comparison ────────────────────────────────────────────────────
results = {
    "First Fit":     (ff.cost(),      ff.num_servers()),
    "Greedy":        (gr.cost(),      gr.num_servers()),
    "Random":        (rs.true_cost(), rs.num_servers()),
    "ML Greedy":     (ml.true_cost(), ml.num_servers()),
}
print_summary(results, opt)

# ── 10. Insights ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("INSIGHTS")
print("=" * 60)
ff_cost   = ff.cost()
gr_cost   = gr.cost()
ml_cost   = ml.true_cost()
rand_cost = rs.true_cost()

print("── Classical baselines (true duration known) ──")
pct = abs(ff_cost - gr_cost) / ff_cost * 100
print(f"Greedy vs First Fit:  {pct:.2f}% "
      f"{'better' if gr_cost < ff_cost else 'worse'}")

print("\n── Fair comparison (duration unknown at arrival) ──")
pct2 = abs(rand_cost - ml_cost) / rand_cost * 100
print(f"ML Greedy vs Random:  {pct2:.2f}% "
      f"{'better' if ml_cost < rand_cost else 'worse'}")

print("\n── Cost of uncertainty ──")
pct3 = abs(ml_cost - gr_cost) / gr_cost * 100
print(f"ML Greedy vs Greedy:  {pct3:.2f}% worse")
print(f"  → This gap = cost of not knowing true duration")
print(f"  → Better ML predictions would close this gap")
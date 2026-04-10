import sys
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scheduler.job import Job
from scheduler.first_fit import FirstFit
from scheduler.greedy import Greedy
from evaluation.metrics import compute_opt, print_summary

CAPACITY  = [1.0, 1.0, 1.0, 1.0]
DATA_PATH = BASE_DIR / "data" / "processed" / "jobs_clean.csv"

# ── 1. Load ────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading clean data")
print("=" * 60)
df = pd.read_csv(DATA_PATH)
print(f"Total jobs: {len(df):,}")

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
    for _, row in df.iterrows()
]
print(f"Jobs built: {len(jobs):,}")
print(f"First job:  {jobs[0]}")
print(f"Last job:   {jobs[-1]}")

# ── 3. Run First Fit ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Running First Fit")
print("=" * 60)
ff = FirstFit(capacity=CAPACITY)
for i, job in enumerate(jobs):
    ff.add_job(job)
    if (i + 1) % 10000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {ff}")

# ── 4. Run Greedy ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Running Greedy")
print("=" * 60)
gr = Greedy(capacity=CAPACITY)
for i, job in enumerate(jobs):
    gr.add_job(job)
    if (i + 1) % 10000 == 0:
        print(f"  Processed {i + 1:,} / {len(jobs):,} jobs...")
print(f"Done — {gr}")

# ── 5. Compute OPT ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Computing OPT lower bound")
print("=" * 60)
print("This may take a moment on 76,000 jobs...")
opt = compute_opt(jobs, capacity=1.0)
print(f"OPT cost: {opt:.4f}")

# ── 6. Summary ────────────────────────────────────────────────────────────
results = {
    "First Fit": (ff.cost(), ff.num_servers()),
    "Greedy":    (gr.cost(), gr.num_servers()),
}
print_summary(results, opt)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.job import Job
from scheduler.first_fit import FirstFit
from scheduler.greedy import Greedy
from evaluation.metrics import compute_opt, print_summary

CAPACITY = [1.0, 1.0, 1.0, 1.0]

jobs = [
    Job(job_id=1, start=0.0, duration=2.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=2, start=0.0, duration=1.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=3, start=0.5, duration=2.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=4, start=1.5, duration=1.0, size=[0.5, 0.5, 0.5, 0.5]),
]

# ── OPT lower bound ────────────────────────────────────────────────────────
print("=" * 50)
print("OPT LOWER BOUND")
print("=" * 50)
opt = compute_opt(jobs, capacity=1.0)
print(f"OPT cost: {opt:.4f}")

# ── Run schedulers ─────────────────────────────────────────────────────────
ff = FirstFit(capacity=CAPACITY)
for job in jobs:
    ff.add_job(job)

gr = Greedy(capacity=CAPACITY)
for job in jobs:
    gr.add_job(job)

# ── Summary ────────────────────────────────────────────────────────────────
results = {
    "First Fit": (ff.cost(), ff.num_servers()),
    "Greedy":    (gr.cost(), gr.num_servers()),
}
print_summary(results, opt)
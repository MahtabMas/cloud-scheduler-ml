import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.job import Job
from scheduler.first_fit import FirstFit
from scheduler.greedy import Greedy

CAPACITY = [1.0, 1.0, 1.0, 1.0]

jobs = [
    Job(job_id=1, start=0.0, duration=2.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=2, start=0.0, duration=1.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=3, start=0.5, duration=2.0, size=[0.5, 0.5, 0.5, 0.5]),
    Job(job_id=4, start=1.5, duration=1.0, size=[0.5, 0.5, 0.5, 0.5]),
]

# ── First Fit ──────────────────────────────────────────────────────────────
print("=" * 50)
print("FIRST FIT")
print("=" * 50)
ff = FirstFit(capacity=CAPACITY)
for job in jobs:
    ff.add_job(job)
print(ff)
print(f"Servers opened: {ff.num_servers()}")
print(f"Total cost:     {ff.cost():.4f}")

# ── Greedy ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("GREEDY")
print("=" * 50)
gr = Greedy(capacity=CAPACITY)
for job in jobs:
    gr.add_job(job)
print(gr)
print(f"Servers opened: {gr.num_servers()}")
print(f"Total cost:     {gr.cost():.4f}")

# ── Comparison ─────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("COMPARISON")
print("=" * 50)
print(f"First Fit cost: {ff.cost():.4f}")
print(f"Greedy cost:    {gr.cost():.4f}")
winner = "Greedy" if gr.cost() < ff.cost() else "First Fit"
print(f"Winner:         {winner}")
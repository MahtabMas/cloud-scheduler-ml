import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.job import Job
from scheduler.server import Server

CAPACITY = [1.0, 1.0, 1.0, 1.0]

# ── Test 1: Create server with first job ───────────────────────────────────
print("=" * 50)
print("TEST 1: Create server with first job")
print("=" * 50)
j1 = Job(job_id=1, start=0.0, duration=2.0, size=[0.5, 0.5, 0.5, 0.5])
s  = Server(capacity=CAPACITY, first_job=j1)
print(s)
print(f"Duration:           {s.duration():.2f}")
print(f"Finishing time:     {s.finishing_time():.2f}")
print(f"Remaining capacity: {s.remaining_capacity()}")

# ── Test 2: Add a second job that fits ─────────────────────────────────────
print("\n" + "=" * 50)
print("TEST 2: Add second job that fits")
print("=" * 50)
j2 = Job(job_id=2, start=0.5, duration=1.0, size=[0.3, 0.3, 0.3, 0.3])
print(f"Placed: {s.add_job(j2)}")
print(s)
print(f"Remaining capacity: {s.remaining_capacity()}")

# ── Test 3: Add a job that does NOT fit ────────────────────────────────────
print("\n" + "=" * 50)
print("TEST 3: Add job that does NOT fit")
print("=" * 50)
j3 = Job(job_id=3, start=0.5, duration=1.0, size=[0.9, 0.9, 0.9, 0.9])
print(f"Placed: {s.add_job(j3)}")

# ── Test 4: Advance time past j2 finish (t=1.6) ────────────────────────────
print("\n" + "=" * 50)
print("TEST 4: Advance time past j2 finish (t=1.6)")
print("=" * 50)
s.advance_time(1.6)
print(s)
print(f"Remaining capacity: {s.remaining_capacity()}")

# ── Test 5: Advance time past j1 finish (t=2.1) ────────────────────────────
print("\n" + "=" * 50)
print("TEST 5: Advance time past j1 finish (t=2.1) — server deactivates")
print("=" * 50)
s.advance_time(2.1)
print(s)
print(f"Is active: {s.is_active}")
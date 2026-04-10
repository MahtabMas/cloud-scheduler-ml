import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.job import Job

j = Job(job_id=87940, start=0.999, duration=0.028, size=[0.125, 0.064, 0.091, 0.1])
print(j)
print(f'end = {j.end:.4f}')
print(f'size = {j.size}')
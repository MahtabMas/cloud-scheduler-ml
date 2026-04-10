import sys
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scheduler.job import Job
from scheduler.server import Server
from ml.features import predict_duration


# Online version of Greedy: uses ML-predicted duration for placement decisions.
# Placement uses predicted end times, cost is measured on true end times.
class MLScheduler:
    def __init__(self, capacity, model):
        self.capacity             = capacity
        self.model                = model
        self.all_servers          = []
        self.cur_time             = 0.0
        self.server_true_ends     = {}   # server_idx → [true end times of jobs placed on it]
        self.true_durations       = []   # for prediction analysis
        self.predicted_durations  = []

    def _predict_duration(self, job):
        # only uses features available at arrival time
        hour_of_day  = (job.start % 1) * 24
        day_of_trace = int(job.start)

        features = np.array([[
            job.size[0],   # core
            job.size[1],   # memory
            job.size[2],   # ssd
            job.size[3],   # nic
            hour_of_day,
            day_of_trace,
        ]])

        predicted  = predict_duration(self.model, features)[0]
        correction = 0.72  # compensates for systematic overprediction bias
        return max(predicted * correction, 0.001)

    def add_job(self, job):
        assert job.start >= self.cur_time, "Jobs must arrive in non-decreasing order of start time"
        self.cur_time = job.start

        pred_duration = self._predict_duration(job)
        self.true_durations.append(job.duration)
        self.predicted_durations.append(pred_duration)

        # shadow job uses predicted duration, this is what the scheduler sees
        shadow_job = Job(
            job_id   = job.job_id,
            start    = job.start,
            duration = pred_duration,
            size     = job.size
        )

        active_servers = [
            (idx, s) for idx, s in enumerate(self.all_servers)
            if s.is_active_at(shadow_job.start)
        ]
        active_servers.sort(key=lambda x: x[1].finishing_time(), reverse=True)

        placed = False
        for idx, server in active_servers:
            if server.add_job(shadow_job):
                self.server_true_ends[idx].append(job.start + job.duration)
                placed = True
                break

        if not placed:
            new_idx = len(self.all_servers)
            self.all_servers.append(Server(capacity=self.capacity, first_job=shadow_job))
            self.server_true_ends[new_idx] = [job.start + job.duration]

    def cost(self):
        # predicted cost: based on predicted durations
        return sum(s.duration() for s in self.all_servers)

    def true_cost(self):
        # true cost: max true end time per server minus server start time
        total = 0.0
        for idx, server in enumerate(self.all_servers):
            if idx in self.server_true_ends and self.server_true_ends[idx]:
                total += max(self.server_true_ends[idx]) - server.start_time
        return total

    def num_servers(self):
        return len(self.all_servers)

    def prediction_stats(self):
        true = np.array(self.true_durations)
        pred = np.array(self.predicted_durations)
        return {
            'mae_days':   np.mean(np.abs(true - pred)),
            'mae_hours':  np.mean(np.abs(true - pred)) * 24,
            'rmse_days':  np.sqrt(np.mean((true - pred) ** 2)),
            'rmse_hours': np.sqrt(np.mean((true - pred) ** 2)) * 24,
        }

    def __repr__(self):
        return (f"MLScheduler("
                f"servers={self.num_servers()}, "
                f"predicted_cost={self.cost():.4f}, "
                f"true_cost={self.true_cost():.4f})")


# Fair baseline: uses random duration predictions instead of ML.
# Demonstrates the value of ML predictions over no prediction at all.
class RandomScheduler:
    def __init__(self, capacity, mean_duration, std_duration):
        self.capacity         = capacity
        self.mean_duration    = mean_duration
        self.std_duration     = std_duration
        self.all_servers      = []
        self.cur_time         = 0.0
        self.server_true_ends = {}

    def _random_duration(self):
        import random
        return max(random.gauss(self.mean_duration, self.std_duration), 0.001)

    def add_job(self, job):
        assert job.start >= self.cur_time, "Jobs must arrive in non-decreasing order of start time"
        self.cur_time = job.start

        shadow_job = Job(
            job_id   = job.job_id,
            start    = job.start,
            duration = self._random_duration(),
            size     = job.size
        )

        placed = False
        for idx, server in enumerate(self.all_servers):
            if not server.is_active_at(shadow_job.start):
                continue
            if server.add_job(shadow_job):
                self.server_true_ends[idx].append(job.start + job.duration)
                placed = True
                break

        if not placed:
            new_idx = len(self.all_servers)
            self.all_servers.append(Server(capacity=self.capacity, first_job=shadow_job))
            self.server_true_ends[new_idx] = [job.start + job.duration]

    def true_cost(self):
        total = 0.0
        for idx, server in enumerate(self.all_servers):
            if idx in self.server_true_ends and self.server_true_ends[idx]:
                total += max(self.server_true_ends[idx]) - server.start_time
        return total

    def num_servers(self):
        return len(self.all_servers)

    def __repr__(self):
        return (f"RandomScheduler("
                f"servers={self.num_servers()}, "
                f"true_cost={self.true_cost():.4f})")
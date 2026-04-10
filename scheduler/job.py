# Represents a single job (VM request) in the cloud scheduling simulation.
class Job:
    def __init__(self, job_id, start, duration, size):
        self.job_id   = job_id    # unique identifier (vmId from dataset)
        self.start    = start     # arrival time in days
        self.duration = duration  # how long the job runs (true or predicted)
        self.end      = start + duration
        self.size     = size      # [core, memory, ssd, nic] each in [0, 1]

    def __repr__(self):
        return (f"Job(id={self.job_id}, "
                f"start={self.start:.4f}, "
                f"end={self.end:.4f}, "
                f"size={[round(s, 3) for s in self.size]})")
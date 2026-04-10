from scheduler.server import Server


# Clairvoyant algorithm: sorts active servers by finishing time (decreasing) and places the job in the first server with sufficient capacity.
# Proposed in: Li, Masoori, Narayanan, Pankratov. ICDCN 2025.
class Greedy:
    def __init__(self, capacity):
        self.capacity    = capacity
        self.all_servers = []    # all servers ever opened
        self.cur_time    = 0.0

    def add_job(self, job):
        assert job.start >= self.cur_time, "Jobs must arrive in non-decreasing order of start time"
        self.cur_time = job.start

        # only consider servers still active at job arrival time
        active_servers = [s for s in self.all_servers
                          if s.is_active_at(job.start)]

        # sort by finishing time decreasing — prefers longest running servers
        active_servers.sort(key=lambda s: s.finishing_time(), reverse=True)

        placed = False
        for server in active_servers:
            if server.add_job(job):
                placed = True
                break

        if not placed:
            new_server = Server(capacity=self.capacity, first_job=job)
            self.all_servers.append(new_server)

    def cost(self):
        return sum(s.duration() for s in self.all_servers)

    def num_servers(self):
        return len(self.all_servers)

    def __repr__(self):
        return (f"Greedy("
                f"servers={self.num_servers()}, "
                f"cost={self.cost():.4f})")
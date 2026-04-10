import math


# OPT lower bound and competitive ratio evaluation.
# Translated from C++ Opt_dimensional class.


def compute_opt(jobs, capacity=1.0):
    # collect all event times: job starts and ends
    event_times = sorted(set(
        t for job in jobs for t in (job.start, job.end)
    ))

    num_dims = len(jobs[0].size)
    opt_cost = 0.0

    for i in range(len(event_times) - 1):
        t_start  = event_times[i]
        duration = event_times[i + 1] - t_start

        # compute total load in each dimension at t_start
        load = [0.0] * num_dims
        for job in jobs:
            if job.start <= t_start < job.end:
                for d in range(num_dims):
                    load[d] += job.size[d]

        # ceiling divide by capacity, take max across dimensions
        # capacity = 1.0 so ceil(load[d] / 1.0) = ceil(load[d])
        max_ceil = max(math.ceil(load[d] / capacity) for d in range(num_dims))

        if max_ceil > 0:
            opt_cost += duration * max_ceil

    return opt_cost


def competitive_ratio(algorithm_cost, opt_cost):
    # ratio = 1.0 means optimal, ratio = 2.0 means twice the optimal cost
    if opt_cost == 0:
        return float('inf')
    return algorithm_cost / opt_cost


def print_summary(results, opt_cost):
    print("\n" + "=" * 60)
    print(f"{'EVALUATION SUMMARY':^60}")
    print("=" * 60)
    print(f"OPT lower bound: {opt_cost:.4f}")
    print("-" * 60)
    print(f"{'Algorithm':<20} {'Cost':>10} {'Servers':>10} {'Ratio':>10}")
    print("-" * 60)
    for name, (cost, servers) in results.items():
        ratio = competitive_ratio(cost, opt_cost)
        print(f"{name:<20} {cost:>10.4f} {servers:>10} {ratio:>10.4f}")
    print("=" * 60)
# Cloud Scheduler ML

> Can machine learning operationalize a clairvoyant scheduling algorithm 
> in a real online setting?

## Overview

In cloud computing, jobs (virtual machines) arrive over time and must be 
assigned to servers with limited resources in several dimensions for instance: CPU, memory, 
SSD, and network. Classical scheduling algorithms like **First Fit** handle 
this without knowing job duration, but theoretical analysis shows that 
algorithms with access to duration (**clairvoyant** algorithms) can do 
significantly better.

**Greedy** is a clairvoyant scheduling algorithm developed as part of the 
author's published PhD research on online scheduling. It consistently 
outperforms First Fit when true duration is known. But in practice, job 
duration is never known at arrival time.

This project asks a concrete research question:

> *Can we use ML to predict job duration at arrival time, and use those 
> predictions to operationalize Greedy's theoretical advantage in a real 
> online setting?*

We train a **Gradient Boosting** model on 76,089 real Azure VM jobs to 
predict duration from features available at arrival time. We then compare 
four scheduling strategies under a rigorous evaluation framework including 
a theoretical lower bound (OPT).

---

### Related Work

The Greedy scheduling algorithm implemented in this project was proposed in:

> Y. Li, **M. Masoori**, L. Narayanan, and D. Pankratov. 
> **Renting Servers for Multi-Parameter Jobs in the Cloud.**
> In *Proceedings of the 26th International Conference on Distributed 
> Computing and Networking (ICDCN)*, pages 36–45, 2025.

The dataset is derived from a real Azure VM trace described in:

> O. Hadary, L. Marshall, I. Menache, A. Pan, E. E. Greeff, D. Dion, 
> S. Dorminey, S. Joshi, Y. Chen, M. Russinovich, et al. 
> **Protean: VM Allocation Service at Scale.**
> In *14th USENIX Symposium on Operating Systems Design and Implementation 
> (OSDI 20)*, pages 845–861, 2020.


 
>## Key Results

All algorithms evaluated on 15,218 jobs from a held-out test set.

Cost = total server-time used (lower is better).

Competitive Ratio = Cost / OPT lower bound (closer to 1.0 is better).

| Algorithm | Cost | Servers | Ratio | Duration Known? |
|---|---|---|---|---|
| OPT (lower bound) | 479.10 | — | 1.000 | — |
| First Fit | 616.61 | 802 | 1.287 | ❌ NO |
| Greedy *(published, ICDCN 2025)* | 611.56 | 915 | 1.277 | ✅ Yes |
| Random Scheduler | 1745.37 | 455 | 3.643 | ❌ No |
| **ML Greedy** | **728.94** | **1497** | **1.522** | ❌ No |

### What These Numbers Mean

- **Greedy outperforms First Fit** (ratio 1.277 vs 1.287) when true duration 
  is known; confirming its theoretical advantage as a clairvoyant algorithm
- **ML Greedy's cost ratio is 58% lower than Random's** (1.522 vs 3.643).
  Random uses made-up durations drawn from a Gaussian, so this shows that
  predicted durations are far better than guessed ones. It is not a pure test
  of prediction quality, because the two schedulers also use different
  placement orders (Greedy's finishing-time order vs. first-fit order).
- **The gap between ML Greedy (1.522) and Greedy (1.277)** represents the 
  cost of uncertainty; better predictions would close this gap further
- **First Fit remains the strongest non-clairvoyant baseline**, 
  ML Greedy has not yet recovered Greedy's theoretical advantage; 
  meaning our predictions are not yet accurate enough to unlock it fully


## Visualizations

### Scheduling Algorithm Comparison
![Competitive Ratio](plots/competitive_ratio.png)

### Feature Importance: What Predicts Job Duration?
![Feature Importance](plots/feature_importance.png)

### Job Duration by Hour of Day
![Hour vs Duration](plots/hour_vs_duration.png)

### Predicted vs True Duration
![Predicted vs True](plots/predicted_vs_true.png)

### Effect of Log Transform on Duration Distribution
![Duration Distribution](plots/duration_distribution.png)

## Key Insights

### 1. Clairvoyant Algorithms Degrade Under Predicted Inputs
Greedy's placement strategy sorts servers by finishing time; a decision 
that fundamentally requires knowing job duration. When true duration is 
substituted with ML predictions, this sorting criterion becomes noisy, 
causing Greedy to make suboptimal placement decisions. This reveals an 
important principle:

> *Algorithm-prediction compatibility is a key design consideration in 
> ML-enhanced scheduling systems. Non-clairvoyant algorithms like First Fit 
> are inherently more robust to prediction errors because their placement 
> logic does not depend on finish times.*

### 2. The Gap Between Theory and Practice Is Measurable
The difference between Greedy (1.277) and ML Greedy (1.522) is not a 
failure; it is a measurement of how much prediction accuracy is still 
needed before Greedy's theoretical advantage translates into practical 
superiority over First Fit. This provides a concrete, quantitative research 
direction: improve prediction quality until ML Greedy crosses below First Fit.

### 3. Time of Day Is The Strongest Duration Predictor
Feature importance analysis reveals that `hour_of_day` alone explains 65% 
of job duration variance; far more than resource dimensions (CPU, memory, 
SSD, network). This suggests strong workload periodicity in Azure cloud 
environments: jobs submitted at certain hours systematically run longer 
than others.

| Feature | Importance |
|---|---|
| hour_of_day | 0.6533 |
| day_of_trace | 0.1053 |
| ssd | 0.0773 |
| core | 0.0737 |
| memory | 0.0543 |
| nic | 0.0361 |

### 4. Temporal Concept Drift Hurts ML Performance
With a realistic temporal train/test split (train on days 0-11, test on 
days 11-14), model MAE increases from 1.79 to 2.30 hours,  a 28% 
degradation. This highlights temporal distribution shift as a key 
challenge in online cloud scheduling systems, where workload patterns 
evolve over time.


## How It Works

### Pipeline
```
Raw Azure Trace (94,361 jobs)
         │
         ▼
   Data Cleaning
   • Remove jobs < 1 minute duration
   • Engineer time features (hour_of_day, day_of_trace)
   • Log-transform duration target
   • Temporal + random train/test splits
         │
         ▼
   76,089 clean jobs
         │
         ├─────────────────────────────────────┐
         │                                     │
         ▼                                     ▼
  ML Pipeline                        Scheduling Simulation
  • Train Gradient Boosting          • First Fit (non-clairvoyant)
  • Predict log(duration)            • Greedy (clairvoyant)
  • MAE = 1.79 h (random split), 2.30 h (temporal split)                 • ML Greedy (predicted duration)
         │                           • Random (random duration)
         │                                     │
         └─────────────────────────────────────┘
                          │
                          ▼
                     Evaluation
                • OPT lower bound
                • Competitive ratio
                • Cost comparison
```

### Scheduling Algorithms

**First Fit**: Non-clairvoyant. Scans servers in creation order and 
places the job in the first server with sufficient capacity. Does not 
use job duration for placement decisions.

**Greedy** *(ICDCN 2025)*: Clairvoyant. Sorts active servers by 
finishing time in decreasing order and places the job in the first 
server with sufficient capacity. Requires knowing true job duration.

**ML Greedy**: Online version of Greedy. Uses a Gradient Boosting 
model to predict job duration at arrival time. Placement decisions 
use predicted duration instead of true duration. Cost is evaluated 
on true duration for fair comparison.
Predictions are multiplied by a constant 0.72 before placement, to offset
the model's systematic over-prediction of duration. This constant was set
empirically. Tuning it on a separate validation window is future work.

**Random Scheduler**:  Fair baseline for ML comparison. Predicts 
duration randomly from a Gaussian distribution fitted to training 
data. Demonstrates the value of ML predictions over no prediction.

### Evaluation Metric

Cost = sum of all server durations (server-time used).
Competitive Ratio = Cost / OPT lower bound.
OPT is computed using the ceiling lower bound from the theoretical 
analysis in the related paper.


## Dataset

The dataset is a subset of the Azure VM trace from the Protean paper 
(OSDI 2020). It contains VM job records with the following fields:

| Field | Description |
|---|---|
| `starttime` | Job arrival time (days, normalized) |
| `core` | CPU fraction requested (0-1) |
| `memory` | RAM fraction requested (0-1) |
| `ssd` | Storage fraction requested (0-1) |
| `nic` | Network fraction requested (0-1) |
| `duration` | Job runtime in days (target variable) |

**The raw dataset is not included in this repository.**
Download it from the [Protean project page](https://www.usenix.org/conference/osdi20/presentation/hadary)
and place it at `data/raw/Azure_Data2.csv`.

Key statistics after cleaning:
- Raw jobs: 94,361
- Clean jobs: 76,089 (removed 18,272 jobs shorter than 1 minute)
- Time window: 14 days
- Median job duration: 1.28 hours
- Server capacity: [1.0, 1.0, 1.0, 1.0] (normalized)


> **Note:** This dataset subset contains jobs from a **single machine only**.
> The scheduling simulation therefore models a **single-machine bin packing 
> problem** across four resource dimensions. In this context, "servers" 
> represent virtual resource slots; time intervals during which a subset 
> of the machine's capacity is allocated to a set of co-running jobs.
> Extending to multi-machine scheduling is a natural direction for future work

---
## Project Structure
```
cloud-scheduler-ml/
├── data/
│   ├── raw/                    # Raw Azure trace (not included)
│   └── processed/              # Cleaned dataset (generated)
├── scheduler/
│   ├── job.py                  # Job class
│   ├── server.py               # Server class
│   ├── first_fit.py            # First Fit algorithm
│   ├── greedy.py               # Greedy algorithm (ICDCN 2025)
│   └── ml_scheduler.py        # ML Greedy + Random scheduler
├── ml/
│   ├── features.py             # Feature engineering
│   └── train.py                # Model training
├── evaluation/
│   └── metrics.py              # OPT lower bound + competitive ratio
├── models/                     # Saved trained models (generated)
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis
├── plots/                      # Generated visualizations
├── scripts/
│   ├── clean_data.py           # Data cleaning pipeline
│   ├── run_baselines.py        # Run baselines on full dataset
│   ├── run_comparison.py       # Run all schedulers + comparison
│   └── generate_plots.py       # Generate all plots
├── tests/
│   ├── test_server.py          # Server class tests
│   ├── test_schedulers.py      # Scheduler tests
│   └── test_metrics.py         # Metrics tests
├── requirements.txt
└── README.md

---

## How To Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the dataset
```
data/raw/Azure_Data2.csv
```

### 3. Clean the data
```bash
python scripts/clean_data.py
```

### 4. Train the ML model
```bash
python ml/train.py
```

### 5. Run the full comparison
```bash
python scripts/run_comparison.py
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.13 | Core language |
| pandas | Data loading and cleaning |
| numpy | Numerical operations |
| scikit-learn | ML model training and evaluation |
| sortedcontainers | Efficient sorted server management |
| matplotlib / seaborn | Visualization (EDA) |

---

## Author

**Mahtab Masoori**

PhD, Computer Science

Research areas: Online algorithms, scheduling, competitive analysis

Related publication:
> Y. Li, M. Masoori, L. Narayanan, and D. Pankratov.
> **Renting Servers for Multi-Parameter Jobs in the Cloud.**
> In *Proceedings of the 26th International Conference on
> Distributed Computing and Networking (ICDCN)*, pages 36–45, 2025.

import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_PATH  = BASE_DIR / "data" / "processed" / "jobs_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "duration_model_random.pkl"
PLOTS_DIR  = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# consistent style across all plots
plt.rcParams['figure.dpi']       = 150
plt.rcParams['font.size']        = 12
plt.rcParams['axes.spines.top']  = False
plt.rcParams['axes.spines.right']= False

print("Loading data and model...")
df    = pd.read_csv(DATA_PATH)
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
print(f"Data loaded: {len(df):,} jobs")

# ── Plot 1: Duration Distribution (before and after log transform) ─────────
print("Generating Plot 1: Duration Distribution...")

# cap raw duration at 99th percentile for readable plot
cap = df['duration'].quantile(0.99)
df_plot = df[df['duration'] <= cap]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# raw duration — capped for readability
ax1.hist(df_plot['duration'], bins=100, color='steelblue', edgecolor='none')
ax1.set_title('Job Duration — Raw (capped at 99th pct)')
ax1.set_xlabel('Duration (days)')
ax1.set_ylabel('Number of Jobs')
ax1.axvline(df['duration'].median(), color='red', linestyle='--',
            linewidth=1.5, label=f"Median = {df['duration'].median():.3f} days")
ax1.legend()

# log duration
ax2.hist(df['log_duration'], bins=100, color='steelblue', edgecolor='none')
ax2.set_title('Job Duration — Log Transformed')
ax2.set_xlabel('log1p (Duration)')
ax2.set_ylabel('Number of Jobs')
ax2.axvline(df['log_duration'].median(), color='red', linestyle='--',
            linewidth=1.5, label=f"Median = {df['log_duration'].median():.3f}")
ax2.legend()

fig.suptitle('Effect of Log Transform on Duration Distribution', fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'duration_distribution.png')
plt.close()
print("  Saved: duration_distribution.png")

# ── Plot 2: Feature Importance ─────────────────────────────────────────────
print("Generating Plot 2: Feature Importance...")

feature_cols = ['core', 'memory', 'ssd', 'nic', 'hour_of_day', 'day_of_trace']
importances  = model.feature_importances_

# sort by importance
sorted_pairs = sorted(zip(feature_cols, importances),
                      key=lambda x: x[1], reverse=False)
features_sorted, values_sorted = zip(*sorted_pairs)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(features_sorted, values_sorted, color='steelblue', edgecolor='none')

# add value labels on bars
for bar, val in zip(bars, values_sorted):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=10)

ax.set_xlabel('Feature Importance')
ax.set_title('Feature Importance for Duration Prediction\n(Gradient Boosting Model)')
ax.set_xlim(0, max(values_sorted) + 0.08)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'feature_importance.png')
plt.close()
print("  Saved: feature_importance.png")

# ── Plot 3: Predicted vs True Duration ─────────────────────────────────────
print("Generating Plot 3: Predicted vs True Duration...")

from ml.features import FEATURE_COLS, predict_duration

test_df   = df[df['random_split'] == 'test'].copy()
X_test    = test_df[FEATURE_COLS].values
y_test    = test_df['log_duration'].values

true_days = np.expm1(y_test)
pred_days = predict_duration(model, X_test) * 0.72  # apply correction factor

# cap at 99th percentile for readable plot
cap = np.percentile(true_days, 99)
mask = (true_days <= cap) & (pred_days <= cap)

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(true_days[mask], pred_days[mask],
           alpha=0.2, s=5, color='steelblue')

# perfect prediction line
max_val = cap
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='Perfect prediction')

# compute MAE for annotation
mae = np.mean(np.abs(true_days - pred_days))
ax.text(0.05, 0.92, f'MAE = {mae:.4f} days (~{mae*24:.1f} hours)',
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax.set_xlabel('True Duration (days)')
ax.set_ylabel('Predicted Duration (days)')
ax.set_title('Predicted vs True Job Duration\n(Test Set, capped at 99th percentile)')
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'predicted_vs_true.png')
plt.close()
print("  Saved: predicted_vs_true.png")

# ── Plot 4: Competitive Ratio Comparison ───────────────────────────────────
print("Generating Plot 4: Competitive Ratio Comparison...")

algorithms = ['First Fit', 'Greedy', 'ML Greedy', 'Random']
ratios     = [1.2870, 1.2765, 1.5215, 3.6430]
colors     = ['steelblue', 'steelblue', 'darkorange', 'gray']

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(algorithms, ratios, color=colors, edgecolor='none', width=0.5)

# value labels on top of bars
for bar, val in zip(bars, ratios):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
            f'{val:.3f}', ha='center', fontsize=11)

# OPT lower bound line
ax.axhline(y=1.0, color='red', linestyle='--',
           linewidth=1.5, label='OPT lower bound (ratio = 1.0)')

# legend for colors
known   = mpatches.Patch(color='steelblue', label='True duration known')
ml      = mpatches.Patch(color='darkorange', label='ML predicted duration')
random  = mpatches.Patch(color='gray', label='Random predicted duration')
ax.legend(handles=[known, ml, random], loc='upper left')

ax.set_ylabel('Competitive Ratio')
ax.set_title('Scheduling Algorithm Comparison\n')
ax.set_ylim(0, 4.2)
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'competitive_ratio.png')
plt.close()
print("  Saved: competitive_ratio.png")

# ── Plot 5: Hour of Day vs Average Duration ────────────────────────────────
print("Generating Plot 5: Hour of Day vs Duration...")

df['hour_bin'] = df['hour_of_day'].astype(int)
hourly = df.groupby('hour_bin')['duration'].median() * 24  # convert to hours

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(hourly.index, hourly.values, color='steelblue',
        linewidth=2, marker='o', markersize=5)

ax.fill_between(hourly.index, hourly.values,
                alpha=0.15, color='steelblue')

ax.set_xlabel('Hour of Day')
ax.set_ylabel('Median Job Duration (hours)')
ax.set_title('Job Duration by Hour of Day\n')
ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], rotation=45)

# annotate peak — text below peak to avoid title overlap
peak_hour = hourly.idxmax()
peak_val  = hourly.max()
ax.annotate(f'Peak: {peak_val:.2f}h at {peak_hour}:00',
            xy=(peak_hour, peak_val),
            xytext=(peak_hour + 3, peak_val - 0.2),
            arrowprops=dict(arrowstyle='->', color='red'),
            color='red', fontsize=10)

plt.tight_layout()
plt.savefig(PLOTS_DIR / 'hour_vs_duration.png')
plt.close()
print("  Saved: hour_vs_duration.png")

# ── Done ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("ALL PLOTS GENERATED")
print("=" * 50)
print(f"Saved to: {PLOTS_DIR}")
print("\nFiles:")
for f in sorted(PLOTS_DIR.glob("*.png")):
    print(f"  {f.name}")
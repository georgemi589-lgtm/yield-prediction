# ============================================================
#   SEMICONDUCTOR YIELD PREDICTION — MODEL TRAINING
#   File: train_model.py
#   Models: Random Forest + XGBoost + Neural Network
# ============================================================

import numpy as np
import pandas as pd
import os
import pickle
import json
import time
import matplotlib
matplotlib.use('Agg')                    # Don't open popup windows
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── MACHINE LEARNING IMPORTS ─────────────────────────────────
# These are our 3 models — each learns differently
from sklearn.ensemble import RandomForestRegressor       # Model 1
from sklearn.neural_network import MLPRegressor          # Model 2 (Neural Net)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_absolute_error,      # MAE: average error in %
    mean_squared_error,       # MSE: penalizes big errors more
    r2_score                  # R²: how well model fits data (1.0 = perfect)
)
import xgboost as xgb                                    # Model 3 (XGBoost)
import warnings
warnings.filterwarnings('ignore')

# ── CONFIGURATION ────────────────────────────────────────────
DATA_PATH   = "data/semiconductor_yield.csv"
MODEL_DIR   = "models"
REPORT_DIR  = "reports"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Our 10 input features (process parameters)
FEATURES = [
    'temperature', 'pressure', 'voltage',
    'etching_duration', 'deposition_thickness',
    'gas_flow_rate', 'spin_speed', 'humidity',
    'wafer_rotation', 'plasma_power'
]

# What we want to predict
TARGET = 'yield_percentage'

# Colors for our charts
COLORS = {
    'rf':      '#3B82F6',   # Blue  — Random Forest
    'xgb':     '#F59E0B',   # Orange — XGBoost
    'nn':      '#A855F7',   # Purple — Neural Network
    'actual':  '#10B981',   # Green  — Actual values
}

print("=" * 65)
print("  SEMICONDUCTOR YIELD PREDICTION — ML TRAINING PIPELINE")
print("  Random Forest + XGBoost + Neural Network Ensemble")
print("=" * 65)


# ============================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================
print("\n📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  ✓ Loaded: {df.shape[0]} samples × {df.shape[1]} columns")

# Separate features (X) and target (y)
# X = inputs  (the 10 process parameters)
# y = output  (the yield percentage we want to predict)
X = df[FEATURES]
y = df[TARGET]

print(f"  ✓ Features (X): {X.shape}")
print(f"  ✓ Target   (y): {y.shape}")
print(f"  ✓ Yield range: {y.min():.1f}% to {y.max():.1f}%")

# ── TRAIN/TEST SPLIT ─────────────────────────────────────────
# 80% for training, 20% for testing
# random_state=42 means the split is always the same
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n  Split: {len(X_train)} train | {len(X_test)} test")

# ── FEATURE SCALING ──────────────────────────────────────────
# StandardScaler makes all features the same scale
# Without this, temperature (900) would dominate voltage (3.5)
# Think of it like converting miles and km to the same unit
print("\n⚙️  Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Learn scale from train
X_test_scaled  = scaler.transform(X_test)       # Apply same scale to test
print("  ✓ Features scaled (mean=0, std=1)")


# ============================================================
# STEP 2: TRAIN ALL 3 MODELS
# ============================================================
print("\n🧠 Training Models...")

trained_models = {}
train_times    = {}

# ── MODEL 1: RANDOM FOREST ───────────────────────────────────
# Random Forest = many decision trees voting together
# Like asking 200 experts and taking the average answer
print("\n  [1/3] Random Forest Regressor...")
t0 = time.time()
rf_model = RandomForestRegressor(
    n_estimators=200,      # 200 trees
    max_depth=15,          # How deep each tree can go
    min_samples_split=5,   # Minimum samples to split a node
    random_state=42,
    n_jobs=-1              # Use all CPU cores
)
rf_model.fit(X_train_scaled, y_train)
train_times['rf'] = time.time() - t0
trained_models['rf'] = rf_model
print(f"  ✓ Done in {train_times['rf']:.1f}s")

# ── MODEL 2: XGBOOST ─────────────────────────────────────────
# XGBoost = Extreme Gradient Boosting
# Builds trees one by one, each fixing the previous one's mistakes
# One of the most powerful ML algorithms in industry
print("\n  [2/3] XGBoost Regressor...")
t0 = time.time()
xgb_model = xgb.XGBRegressor(
    n_estimators=200,      # 200 rounds of boosting
    learning_rate=0.05,    # How much each tree corrects mistakes
    max_depth=6,           # Tree depth
    subsample=0.8,         # Use 80% of data per tree (prevents overfitting)
    colsample_bytree=0.8,  # Use 80% of features per tree
    random_state=42,
    verbosity=0            # Don't print XGBoost's own messages
)
xgb_model.fit(X_train_scaled, y_train)
train_times['xgb'] = time.time() - t0
trained_models['xgb'] = xgb_model
print(f"  ✓ Done in {train_times['xgb']:.1f}s")

# ── MODEL 3: NEURAL NETWORK ──────────────────────────────────
# MLP = Multi-Layer Perceptron
# Layers of neurons that learn complex patterns
# 256 → 128 → 64 → 32 neurons (getting smaller = extracting essence)
print("\n  [3/3] Neural Network (MLP)...")
t0 = time.time()
nn_model = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64, 32),  # 4 hidden layers
    activation='relu',         # ReLU activation function
    solver='adam',             # Adam optimizer (best for most cases)
    learning_rate='adaptive',  # Adjusts learning rate automatically
    max_iter=500,              # Maximum training iterations
    random_state=42,
    early_stopping=True,       # Stop if not improving
    validation_fraction=0.1    # Use 10% of training data for validation
)
nn_model.fit(X_train_scaled, y_train)
train_times['nn'] = time.time() - t0
trained_models['nn'] = nn_model
print(f"  ✓ Done in {train_times['nn']:.1f}s")


# ============================================================
# STEP 3: EVALUATE ALL MODELS
# ============================================================
print("\n📊 Evaluating Model Performance...")
print(f"\n  {'Model':<20} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'Time':>8}")
print(f"  {'-'*55}")

results = {}
predictions = {}

model_display = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'nn': 'Neural Network'}

for name, model in trained_models.items():
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    results[name] = {'mae': mae, 'rmse': rmse, 'r2': r2,
                     'time': train_times[name]}

    print(f"  {model_display[name]:<20} {mae:>7.2f}% {rmse:>7.2f}% {r2:>7.4f} {train_times[name]:>6.1f}s")

# ── FIND BEST MODEL ──────────────────────────────────────────
# Best model = highest R² score
best_name  = max(results, key=lambda x: results[x]['r2'])
best_model = trained_models[best_name]
print(f"\n  🏆 Best Model: {model_display[best_name]} (R² = {results[best_name]['r2']:.4f})")


# ============================================================
# STEP 4: FEATURE IMPORTANCE
# ============================================================
print("\n🔍 Calculating Feature Importance...")

# Feature importance = which parameters affect yield the most?
# Higher = more important for predicting yield
rf_importance  = rf_model.feature_importances_
xgb_importance = xgb_model.feature_importances_

# Average importance across both tree-based models
avg_importance = (rf_importance + xgb_importance) / 2
importance_df  = pd.DataFrame({
    'feature':    FEATURES,
    'rf_imp':     rf_importance,
    'xgb_imp':    xgb_importance,
    'avg_imp':    avg_importance,
}).sort_values('avg_imp', ascending=False)

print("\n  Top 5 Most Important Parameters:")
for i, row in importance_df.head(5).iterrows():
    bar = "█" * int(row['avg_imp'] * 100)
    print(f"  {row['feature']:<25} {row['avg_imp']*100:>5.1f}% {bar}")


# ============================================================
# STEP 5: VISUALIZATIONS
# ============================================================
print("\n📈 Generating Visualizations...")

# ── CHART 1: MODEL COMPARISON DASHBOARD ─────────────────────
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0A0E17')
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
for ax in axes:
    ax.set_facecolor('#111827')
    for spine in ax.spines.values():
        spine.set_edgecolor('#1E2D40')

model_names  = ['Random Forest', 'XGBoost', 'Neural Network']
model_keys   = ['rf', 'xgb', 'nn']
model_colors = [COLORS['rf'], COLORS['xgb'], COLORS['nn']]

# ── Chart 1a: R² Score Comparison ───────────────────────────
ax = axes[0]
r2_vals = [results[k]['r2'] for k in model_keys]
bars    = ax.bar(model_names, r2_vals, color=model_colors,
                 edgecolor='#1E2D40', zorder=3)
ax.set_ylim(0, 1.1)
ax.set_title('R² Score (Higher = Better)', color='#58A6FF',
             fontweight='bold', fontsize=12)
ax.set_ylabel('R² Score', color='#94A3B8')
ax.yaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(colors='#C9D1D9', labelsize=9)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.4f}', ha='center', color='white',
            fontweight='bold', fontsize=10)

# ── Chart 1b: MAE Comparison ─────────────────────────────────
ax = axes[1]
mae_vals = [results[k]['mae'] for k in model_keys]
bars     = ax.bar(model_names, mae_vals, color=model_colors,
                  edgecolor='#1E2D40', zorder=3)
ax.set_title('MAE — Mean Absolute Error (Lower = Better)',
             color='#58A6FF', fontweight='bold', fontsize=12)
ax.set_ylabel('Error (%)', color='#94A3B8')
ax.yaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(colors='#C9D1D9', labelsize=9)
for bar, val in zip(bars, mae_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}%', ha='center', color='white',
            fontweight='bold', fontsize=10)

# ── Chart 1c: Feature Importance ─────────────────────────────
ax = axes[2]
imp_sorted = importance_df.sort_values('avg_imp', ascending=True)
colors_imp = plt.cm.viridis(np.linspace(0.3, 0.9, len(FEATURES)))
ax.barh(imp_sorted['feature'], imp_sorted['avg_imp'] * 100,
        color=colors_imp, edgecolor='#1E2D40', zorder=3)
ax.set_title('Feature Importance — What Affects Yield Most',
             color='#58A6FF', fontweight='bold', fontsize=12)
ax.set_xlabel('Importance (%)', color='#94A3B8')
ax.xaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(colors='#C9D1D9', labelsize=9)

# ── Chart 1d: Actual vs Predicted (Best Model) ───────────────
ax = axes[3]
y_pred_best = predictions[best_name]
ax.scatter(y_test, y_pred_best, alpha=0.4, s=15,
           color=COLORS[best_name], zorder=3)
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
ax.plot([min_val, max_val], [min_val, max_val],
        'r--', linewidth=2, label='Perfect prediction', zorder=4)
ax.set_title(f'Actual vs Predicted — {model_display[best_name]}',
             color='#58A6FF', fontweight='bold', fontsize=12)
ax.set_xlabel('Actual Yield (%)', color='#94A3B8')
ax.set_ylabel('Predicted Yield (%)', color='#94A3B8')
ax.legend(facecolor='#111827', labelcolor='white', fontsize=9)
ax.tick_params(colors='#C9D1D9', labelsize=9)
ax.xaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.4, zorder=0)
ax.yaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.4, zorder=0)
ax.set_axisbelow(True)

# ── Chart 1e: Yield Distribution ─────────────────────────────
ax = axes[4]
ax.hist(y_test, bins=30, alpha=0.6, color=COLORS['actual'],
        label='Actual', edgecolor='#1E2D40', zorder=3)
ax.hist(y_pred_best, bins=30, alpha=0.6, color=COLORS[best_name],
        label='Predicted', edgecolor='#1E2D40', zorder=3)
ax.set_title('Yield Distribution — Actual vs Predicted',
             color='#58A6FF', fontweight='bold', fontsize=12)
ax.set_xlabel('Yield (%)', color='#94A3B8')
ax.set_ylabel('Count', color='#94A3B8')
ax.legend(facecolor='#111827', labelcolor='white', fontsize=9)
ax.tick_params(colors='#C9D1D9', labelsize=9)
ax.yaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.4, zorder=0)
ax.set_axisbelow(True)

# ── Chart 1f: Summary Card ────────────────────────────────────
ax = axes[5]
ax.axis('off')
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
             facecolor='#1A2235', edgecolor='#1E2D40', linewidth=2))
ax.text(0.5, 0.95, 'MODEL SUMMARY', transform=ax.transAxes,
        ha='center', va='top', color='#58A6FF',
        fontsize=14, fontweight='bold')

summary_stats = [
    ('BEST MODEL',    model_display[best_name],              '#F9A825'),
    ('R² SCORE',      f"{results[best_name]['r2']:.4f}",     '#10B981'),
    ('MAE',           f"{results[best_name]['mae']:.2f}%",   '#3B82F6'),
    ('RMSE',          f"{results[best_name]['rmse']:.2f}%",  '#A855F7'),
    ('TRAIN SAMPLES', '1,600',                               '#C9D1D9'),
    ('TEST SAMPLES',  '400',                                  '#C9D1D9'),
    ('FEATURES',      '10 parameters',                       '#C9D1D9'),
]
for i, (label, value, color) in enumerate(summary_stats):
    y_pos = 0.82 - i * 0.115
    ax.text(0.08, y_pos, label, transform=ax.transAxes,
            color='#64748B', fontsize=9)
    ax.text(0.92, y_pos, value, transform=ax.transAxes,
            ha='right', color=color, fontsize=11, fontweight='bold')

fig.suptitle('Semiconductor Yield Prediction — Model Performance Dashboard',
             color='white', fontsize=16, fontweight='bold')
plt.savefig(f'{REPORT_DIR}/model_dashboard.png', dpi=150,
            bbox_inches='tight', facecolor='#0A0E17')
plt.close()
print("  ✓ Saved: reports/model_dashboard.png")

# ── CHART 2: CORRELATION HEATMAP ─────────────────────────────
fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('#0A0E17')
ax.set_facecolor('#111827')

corr_matrix = df[FEATURES + [TARGET]].corr()
mask        = np.zeros_like(corr_matrix, dtype=bool)
np.fill_diagonal(mask, True)

sns.heatmap(
    corr_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
    center=0, ax=ax, linewidths=0.5, linecolor='#0A0E17',
    annot_kws={'size': 9, 'color': 'white'},
    mask=mask
)
ax.set_title('Feature Correlation Matrix\n(How each parameter relates to yield)',
             color='white', fontsize=14, fontweight='bold', pad=15)
ax.tick_params(colors='#C9D1D9', labelsize=9)
plt.tight_layout()
plt.savefig(f'{REPORT_DIR}/correlation_heatmap.png', dpi=150,
            bbox_inches='tight', facecolor='#0A0E17')
plt.close()
print("  ✓ Saved: reports/correlation_heatmap.png")

# ── CHART 3: RESIDUAL PLOT ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#0A0E17')

for ax, (key, name) in zip(axes, zip(model_keys, model_names)):
    ax.set_facecolor('#111827')
    for spine in ax.spines.values():
        spine.set_edgecolor('#1E2D40')
    residuals = y_test.values - predictions[key]
    ax.scatter(predictions[key], residuals, alpha=0.4, s=15,
               color=COLORS[key], zorder=3)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, zorder=4)
    ax.set_title(f'Residuals — {name}', color='#58A6FF',
                 fontweight='bold', fontsize=11)
    ax.set_xlabel('Predicted Yield (%)', color='#94A3B8')
    ax.set_ylabel('Residual (Actual - Predicted)', color='#94A3B8')
    ax.tick_params(colors='#C9D1D9', labelsize=9)
    ax.xaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.4, zorder=0)
    ax.yaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.05, 0.95, f'R²={results[key]["r2"]:.4f}\nMAE={results[key]["mae"]:.2f}%',
            transform=ax.transAxes, va='top', color='white',
            fontsize=10, fontweight='bold',
            bbox=dict(facecolor='#1A2235', edgecolor='#1E2D40',
                      boxstyle='round,pad=0.4'))

fig.suptitle('Residual Analysis — All Models',
             color='white', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{REPORT_DIR}/residual_plots.png', dpi=150,
            bbox_inches='tight', facecolor='#0A0E17')
plt.close()
print("  ✓ Saved: reports/residual_plots.png")


# ============================================================
# STEP 6: SAVE MODEL & RESULTS
# ============================================================
print("\n💾 Saving model...")

model_data = {
    'models':          trained_models,
    'scaler':          scaler,
    'features':        FEATURES,
    'best_model':      best_name,
    'results':         results,
    'importance_df':   importance_df.to_dict(),
}
model_path = os.path.join(MODEL_DIR, 'yield_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(model_data, f)
print(f"  ✓ Model saved: {model_path}")

# Save results as JSON (easy to read later)
results_json = {
    'best_model':  model_display[best_name],
    'models': {
        model_display[k]: {
            'r2':   round(v['r2'],   4),
            'mae':  round(v['mae'],  4),
            'rmse': round(v['rmse'], 4),
        }
        for k, v in results.items()
    },
    'feature_importance': {
        row['feature']: round(float(row['avg_imp']), 4)
        for _, row in importance_df.iterrows()
    }
}
with open(f'{REPORT_DIR}/results.json', 'w') as f:
    json.dump(results_json, f, indent=2)
print(f"  ✓ Results saved: reports/results.json")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 65)
print("  ✅ TRAINING COMPLETE!")
print("=" * 65)
print(f"\n  {'Model':<20} {'R²':>8} {'MAE':>10} {'RMSE':>10}")
print(f"  {'-'*50}")
for k in model_keys:
    marker = " 🏆" if k == best_name else ""
    print(f"  {model_display[k]:<20} "
          f"{results[k]['r2']:>8.4f} "
          f"{results[k]['mae']:>9.2f}% "
          f"{results[k]['rmse']:>9.2f}%{marker}")
print(f"\n  Top Feature: {importance_df.iloc[0]['feature']}")
print(f"  Importance:  {importance_df.iloc[0]['avg_imp']*100:.1f}%")
print("=" * 65 + "\n")
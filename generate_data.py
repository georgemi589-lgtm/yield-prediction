# ============================================================
#   SEMICONDUCTOR YIELD PREDICTION
#   File: generate_data.py
#   Purpose: Generate realistic synthetic manufacturing data
# ============================================================

# ── WHAT ARE IMPORTS? ────────────────────────────────────────
# We bring in tools we need, like opening a toolbox before work
import numpy as np          # For math and random numbers
import pandas as pd         # For working with data tables (like Excel)
import os                   # For creating folders
import json                 # For saving settings as text

# Set random seed — this means every time you run this,
# you get the SAME random data. Good for reproducibility.
np.random.seed(42)

# ── CONFIGURATION ────────────────────────────────────────────
NUM_SAMPLES = 2000          # How many manufacturing batches to simulate
OUTPUT_DIR  = "data"        # Folder to save our data
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Create folder if it doesn't exist

print("=" * 60)
print("  SEMICONDUCTOR YIELD PREDICTION — DATA GENERATION")
print("=" * 60)

# ============================================================
# WHAT IS YIELD?
# Yield = percentage of chips that actually work
# Example: Make 1000 chips → 870 work → Yield = 87%
# Our AI will PREDICT yield before manufacturing finishes
# ============================================================

# ── GENERATE PROCESS PARAMETERS ─────────────────────────────
# These are the inputs to our model — what happens during manufacturing
# Each parameter has a realistic range based on real semiconductor fabs

print("\n📊 Generating manufacturing process parameters...")

# Temperature in Celsius — ideal range: 800-1000°C
# Too hot or too cold = bad yield
temperature = np.random.normal(loc=900, scale=50, size=NUM_SAMPLES)
temperature = np.clip(temperature, 750, 1050)  # clip = keep within range

# Pressure in mTorr — ideal range: 200-400 mTorr
pressure = np.random.normal(loc=300, scale=40, size=NUM_SAMPLES)
pressure = np.clip(pressure, 150, 500)

# Voltage in Volts — ideal range: 3.2-3.8V
voltage = np.random.normal(loc=3.5, scale=0.2, size=NUM_SAMPLES)
voltage = np.clip(voltage, 2.8, 4.2)

# Etching Duration in seconds — ideal range: 45-75 seconds
etching_duration = np.random.normal(loc=60, scale=8, size=NUM_SAMPLES)
etching_duration = np.clip(etching_duration, 30, 90)

# Deposition Thickness in nanometers — ideal range: 95-105 nm
deposition_thickness = np.random.normal(loc=100, scale=5, size=NUM_SAMPLES)
deposition_thickness = np.clip(deposition_thickness, 80, 120)

# Gas Flow Rate in sccm (standard cubic centimeters per minute)
gas_flow_rate = np.random.normal(loc=50, scale=8, size=NUM_SAMPLES)
gas_flow_rate = np.clip(gas_flow_rate, 25, 80)

# Spin Speed in RPM — for photoresist coating
spin_speed = np.random.normal(loc=3000, scale=200, size=NUM_SAMPLES)
spin_speed = np.clip(spin_speed, 2000, 4000)

# Chamber Humidity in % — lower is better
humidity = np.random.normal(loc=30, scale=8, size=NUM_SAMPLES)
humidity = np.clip(humidity, 10, 60)

# Wafer Rotation Speed in RPM during deposition
wafer_rotation = np.random.normal(loc=20, scale=3, size=NUM_SAMPLES)
wafer_rotation = np.clip(wafer_rotation, 10, 35)

# Plasma Power in Watts
plasma_power = np.random.normal(loc=500, scale=50, size=NUM_SAMPLES)
plasma_power = np.clip(plasma_power, 350, 650)

print("  ✓ 10 process parameters generated")

# ============================================================
# NOW CALCULATE YIELD
# This is the KEY part — we calculate yield based on how far
# each parameter is from its IDEAL value.
# 
# Think of it like cooking:
# - Perfect temperature = perfect dish
# - Wrong temperature = ruined dish
# The further you are from perfect, the lower the yield.
# ============================================================

print("\n🧮 Calculating yield based on process parameters...")

# ── IDEAL VALUES (perfect manufacturing conditions) ──────────
ideal_temp      = 900
ideal_pressure  = 300
ideal_voltage   = 3.5
ideal_etching   = 60
ideal_thickness = 100
ideal_gas       = 50
ideal_spin      = 3000
ideal_humidity  = 25
ideal_rotation  = 20
ideal_plasma    = 500

# ── CALCULATE DEVIATION FROM IDEAL ──────────────────────────
# The further from ideal, the bigger the penalty on yield
# np.abs() = absolute value (makes negative numbers positive)

temp_effect      = 1 - 0.003  * np.abs(temperature        - ideal_temp)
pressure_effect  = 1 - 0.002  * np.abs(pressure           - ideal_pressure)
voltage_effect   = 1 - 0.8    * np.abs(voltage            - ideal_voltage)
etching_effect   = 1 - 0.004  * np.abs(etching_duration   - ideal_etching)
thickness_effect = 1 - 0.015  * np.abs(deposition_thickness - ideal_thickness)
gas_effect       = 1 - 0.003  * np.abs(gas_flow_rate      - ideal_gas)
spin_effect      = 1 - 0.0001 * np.abs(spin_speed         - ideal_spin)
humidity_effect  = 1 - 0.005  * np.abs(humidity           - ideal_humidity)
rotation_effect  = 1 - 0.008  * np.abs(wafer_rotation     - ideal_rotation)
plasma_effect    = 1 - 0.001  * np.abs(plasma_power       - ideal_plasma)

# ── COMBINE ALL EFFECTS ──────────────────────────────────────
# Multiply all effects together — if any one is very bad, yield drops
# Base yield starts at 95%, then each parameter affects it
base_yield = 95.0

yield_value = (
    base_yield      *
    temp_effect     *
    pressure_effect *
    voltage_effect  *
    etching_effect  *
    thickness_effect *
    gas_effect      *
    spin_effect     *
    humidity_effect *
    rotation_effect *
    plasma_effect
)

# Add some real-world random noise (nothing is perfectly predictable)
noise = np.random.normal(0, 2, NUM_SAMPLES)
yield_value = yield_value + noise

# Keep yield between 0% and 100%
yield_value = np.clip(yield_value, 0, 100)

print("  ✓ Yield values calculated")

# ── YIELD CATEGORY ───────────────────────────────────────────
# Besides the exact number, we also classify yield into categories
# This is useful for quick decisions on the factory floor

def categorize_yield(y):
    """
    Takes a yield percentage and returns a category label.
    This is called a function — it runs the same logic
    for every single yield value.
    """
    if y >= 85:
        return "Excellent"   # Green light — ship it!
    elif y >= 70:
        return "Good"        # Acceptable quality
    elif y >= 55:
        return "Moderate"    # Needs review
    else:
        return "Poor"        # Reject batch

# Apply our function to every yield value
# np.vectorize makes a function work on entire arrays at once
yield_category = np.vectorize(categorize_yield)(yield_value)

print("  ✓ Yield categories assigned")

# ── CREATE THE DATASET TABLE ─────────────────────────────────
# pd.DataFrame creates a table (like an Excel spreadsheet)
# Each key becomes a column name, each array becomes a column

print("\n📋 Building dataset table...")

df = pd.DataFrame({
    # Process Parameters (inputs to our model)
    'temperature':          np.round(temperature, 2),
    'pressure':             np.round(pressure, 2),
    'voltage':              np.round(voltage, 3),
    'etching_duration':     np.round(etching_duration, 2),
    'deposition_thickness': np.round(deposition_thickness, 3),
    'gas_flow_rate':        np.round(gas_flow_rate, 2),
    'spin_speed':           np.round(spin_speed, 1),
    'humidity':             np.round(humidity, 2),
    'wafer_rotation':       np.round(wafer_rotation, 2),
    'plasma_power':         np.round(plasma_power, 2),

    # Target Variables (what we want to predict)
    'yield_percentage':     np.round(yield_value, 2),
    'yield_category':       yield_category,
})

print(f"  ✓ Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

# ── SAVE THE DATASET ─────────────────────────────────────────
csv_path = os.path.join(OUTPUT_DIR, "semiconductor_yield.csv")
df.to_csv(csv_path, index=False)  # index=False = don't save row numbers
print(f"  ✓ Saved: {csv_path}")

# ── PRINT SUMMARY STATISTICS ─────────────────────────────────
print("\n" + "=" * 60)
print("  DATASET SUMMARY")
print("=" * 60)
print(f"  Total samples:     {len(df)}")
print(f"  Features:          10 process parameters")
print(f"  Target:            Yield % + Category")
print(f"\n  Yield Statistics:")
print(f"  Average yield:     {df['yield_percentage'].mean():.2f}%")
print(f"  Highest yield:     {df['yield_percentage'].max():.2f}%")
print(f"  Lowest yield:      {df['yield_percentage'].min():.2f}%")
print(f"  Std deviation:     {df['yield_percentage'].std():.2f}%")

print(f"\n  Yield Categories:")
cat_counts = df['yield_category'].value_counts()
for cat, count in cat_counts.items():
    pct = count / len(df) * 100
    print(f"  {cat:<12}: {count:>5} samples ({pct:.1f}%)")

print("\n" + "=" * 60)
print("  ✅ Data generation complete!")
print("=" * 60 + "\n")
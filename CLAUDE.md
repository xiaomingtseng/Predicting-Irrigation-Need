# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Kaggle Playground Series (Season 6, Episode 4) competition project. The task is a **multiclass classification** problem predicting `Irrigation_Need` (Low / Medium / High) from agricultural and environmental features.

## Environment

Python 3.12+ with `uv` as the package manager. Virtual environment is in `.venv/`.

```bash
# Install dependencies
uv add <package>

# Run main script
uv run main.py
# or
.venv/Scripts/python main.py
```

## Data

| File | Description |
|------|-------------|
| `train.csv` | 630,000 rows, 21 columns including target `Irrigation_Need` |
| `test.csv` | Same columns minus target; IDs start at 630,000 |
| `sample_submission.csv` | Expected output format: `id`, `Irrigation_Need` |

**Features:** `Soil_Type`, `Soil_pH`, `Soil_Moisture`, `Organic_Carbon`, `Electrical_Conductivity`, `Temperature_C`, `Humidity`, `Rainfall_mm`, `Sunlight_Hours`, `Wind_Speed_kmh`, `Crop_Type`, `Crop_Growth_Stage`, `Season`, `Irrigation_Type`, `Water_Source`, `Field_Area_hectare`, `Mulching_Used`, `Previous_Irrigation_mm`, `Region`

**Target:** `Irrigation_Need` — multiclass (Low, Medium, High)

Categorical columns: `Soil_Type`, `Crop_Type`, `Crop_Growth_Stage`, `Season`, `Irrigation_Type`, `Water_Source`, `Mulching_Used`, `Region`

## Code Structure

Currently minimal — `main.py` is the only source file. All modeling code should go there or in new modules at the repo root.

## Submission

Predictions must match `sample_submission.csv` format: two columns `id` and `Irrigation_Need` with string class labels.

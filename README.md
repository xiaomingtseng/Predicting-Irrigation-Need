# Predicting Irrigation Need

Kaggle Playground Series Season 6 Episode 4

## 問題描述

根據土壤、氣候、作物等農業環境特徵，預測農田的灌溉需求等級。

- **類型**：多分類（Multiclass Classification）
- **目標欄位**：`Irrigation_Need`（Low / Medium / High）
- **評估指標**：Log Loss

## 資料集

| 檔案 | 筆數 | 說明 |
|------|------|------|
| `train.csv` | 630,000 | 含目標欄位 |
| `test.csv` | 630,000 | 無目標欄位，ID 從 630,000 起 |
| `sample_submission.csv` | — | 提交格式範例 |

## 目標分布

| 類別 | 筆數 | 佔比 |
|------|------|------|
| Low | 369,917 | 58.7% |
| Medium | 239,074 | 37.9% |
| High | 21,009 | 3.3% |

## 特徵

**類別（8）**：`Soil_Type`, `Crop_Type`, `Crop_Growth_Stage`, `Season`, `Irrigation_Type`, `Water_Source`, `Mulching_Used`, `Region`

**數值（11）**：`Soil_pH`, `Soil_Moisture`, `Organic_Carbon`, `Electrical_Conductivity`, `Temperature_C`, `Humidity`, `Rainfall_mm`, `Sunlight_Hours`, `Wind_Speed_kmh`, `Field_Area_hectare`, `Previous_Irrigation_mm`

缺失值：無

## 成績紀錄

| 日期 | 模型 | OOF Log Loss | Public LB |
|------|------|------|------|
| 2026-04-10 | LightGBM 5-fold CV | 0.05808 | — |

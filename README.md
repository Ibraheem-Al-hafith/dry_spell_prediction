# Dry Spell Prediction

A machine learning project for predicting dry spells using meteorological data. This project implements an ensemble model to forecast 7-day dry spell warnings based on various weather indicators.

## Overview

Dry spells are periods of abnormally dry weather that can have significant impacts on agriculture, water resources, and ecosystems. This project uses historical weather data to train machine learning models that can predict when a dry spell warning should be issued for the next 7 days.

The model combines multiple data sources including soil moisture, temperature, pressure, wind patterns, and sea surface temperatures to make accurate predictions.

## Features

- **Ensemble Modeling**: Combines XGBoost, LightGBM, CatBoost, and Random Forest classifiers
- **Advanced Preprocessing**: Includes weather anomaly detection, feature engineering, and time-series transformations
- **Robust Evaluation**: Uses time-series cross-validation to prevent data leakage
- **Modular Architecture**: Well-organized utilities for data loading, preprocessing, and evaluation
- **Submission Ready**: Generates formatted submission files for competitions

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Dependencies

Install the required packages using pip:

```bash
pip install pandas numpy scikit-learn xgboost catboost lightgbm scipy
```

### Setup

1. Clone or download the project
2. Ensure data files are placed in the `input_data/` directory with the correct structure
3. Run the main script

## Usage

### Running the Model

Execute the main pipeline:

```bash
python main.py
```

This will:
1. Load and merge training/test data
2. Perform preprocessing and feature engineering
3. Train the ensemble model using time-series cross-validation
4. Generate predictions on test data
5. Create submission files in the `submissions/` directory

### Output

The script generates:
- `submissions/submission.csv`: Prediction results
- `submissions/submission.zip`: Compressed submission file

## Project Structure

```
dry_spell_prediction/
├── main.py                 # Main execution script
├── experiments/            # Jupyter notebooks for analysis
│   ├── EDA.ipynb          # Exploratory Data Analysis
│   └── Modelling.ipynb    # Model experimentation
├── final/                  # Final processing scripts
│   └── extracting.py      # Data extraction utilities
├── input_data/             # Raw data directory
│   ├── train/             # Training data files
│   └── test/              # Test data files
├── submissions/            # Output directory for predictions
├── utils/                  # Utility modules
│   ├── __init__.py        # Package initialization
│   ├── cleaning.py        # Data cleaning functions
│   ├── data.py            # Data loading and merging
│   ├── evaluation.py      # Model evaluation utilities
│   └── preprocessing.py   # Feature engineering and preprocessing
└── README.md              # This file
```

## Data Description

The model uses multiple meteorological datasets:

### Training Data (`input_data/train/`)
- **5cm soil moist CFS_train.csv**: Soil moisture data
- **dew point_train.csv**: Dew point temperature
- **max surface temp era5 max_train.csv**: Maximum surface temperature
- **sea level pressure era5_train.csv**: Sea level pressure
- **solution_train.csv**: Target variable (dry spell warnings)
- **sst_cameroon_train.csv**: Sea surface temperature (Cameroon)
- **sst_indian_ocean_train.csv**: Sea surface temperature (Indian Ocean)
- **sudd water deficit_train.csv**: Water deficit data
- **surface pressure era5_train.csv**: Surface pressure
- **temp_trimmed_train.csv**: Temperature data
- **u10_2002_2019_JulOct_train.csv**: Wind component data
- **vapour pressure deficit_train.csv**: Vapour pressure deficit

### Test Data (`input_data/test/`)
Corresponding test files with the same structure but without target labels.

All data is time-series with daily granularity, merged on the `date` column.

## Methodology

### Preprocessing Pipeline
1. **Data Loading**: Merges multiple CSV files on date
2. **Date Feature Engineering**: Extracts cyclical features (day of year, month)
3. **Weather Anomalies**: Calculates rolling statistics and anomalies
4. **Advanced Physics Features**: Computes derived meteorological features
5. **Feature Selection**: Drops correlated/redundant features
6. **Standardization**: Scales features using robust statistics
7. **Imputation**: Handles missing values

### Model Architecture
- **Ensemble Approach**: Voting classifier combining multiple algorithms
- **Base Models**:
  - LightGBM (Light Gradient Boosting Machine)
  - XGBoost (Extreme Gradient Boosting)
  - CatBoost (Categorical Boosting)
  - Random Forest
  - Feature-selected pipeline with Logistic Regression and Decision Tree

### Evaluation
- **Cross-Validation**: TimeSeriesSplit to maintain temporal order
- **Metrics**: Accuracy and F1-score
- **Validation Strategy**: 5-fold time-series split to prevent data leakage

## Configuration

Key parameters can be modified in `main.py`:

- **Model Selection**: Change the final model in the pipeline
- **Cross-Validation**: Adjust number of splits or strategy
- **Features**: Modify feature selection and engineering
- **Preprocessing**: Customize transformers in the pipeline

## Contributing

To contribute to this project:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open-source. Please check the license file for details.

## Acknowledgments

- Built using scikit-learn, XGBoost, LightGBM, and CatBoost
- Weather data sources: ERA5, CFS, and other meteorological datasets
- Inspired by machine learning competitions focused on climate prediction
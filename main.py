from pathlib import Path
import pandas as pd
import zipfile
import numpy as np

# Local Imports
from utils.data import load_csvs
from utils.evaluation import EvaluationEngine
from utils.preprocessing import (
    WeatherAnomalyTransformer, 
    DateConverter, 
    DataStandardizer, 
    FeatureDropper,
    AdvancedPhysicalFeatures
)

# Scikit-learn & Models
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline

# Boosters
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

# --- Constants ---
DATA_DIR = Path("./input_data")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR  = DATA_DIR / "test"
LABEL_COL = "dryspell_warn_7d"
DATE_COL  = "date"

def build_ensemble_model() -> VotingClassifier:
    """Constructs the VotingClassifier with XGB, LGBM, CatBoost, and RF."""
    
    # Sub-pipeline for feature selection
    selection_pipe = Pipeline([
        ("scaler", RobustScaler()),
        ('feature_selection', SelectFromModel(
            RandomForestClassifier(n_estimators=100, random_state=42)
        )),
        ("classifier", VotingClassifier(estimators=[
            ('lr', LogisticRegression(random_state=42)),
            ('dt', DecisionTreeClassifier(random_state=42)),
            ('lgbm', LGBMClassifier(verbose=-1, random_state=42))
        ], voting='soft'))
    ])

    # Main Voting Ensemble
    ensemble = VotingClassifier(estimators=[
        ('lgbm', LGBMClassifier(verbose=-1, random_state=42)),
        ('xgb', XGBClassifier(max_depth=6, random_state=42)),
        ('cb', CatBoostClassifier(verbose=0, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('selection', selection_pipe),
    ], voting='soft')
    
    return ensemble

def main():
    print("--- Starting Pipeline Execution ---")
    
    # 1. Data Loading
    print("Loading training data...")
    train_df = load_csvs(TRAIN_DIR, merge_columns=DATE_COL)
    
    print("Loading testing data...")
    test_df = load_csvs(TEST_DIR, merge_columns=DATE_COL)
    test_df.columns = [col.replace('test', 'train') for col in test_df.columns]

    # 2. Drop High Null Columns
    to_drop_nulls = test_df.loc[:, test_df.isnull().sum() > 2].columns.tolist()
    train_df = train_df.drop(columns=to_drop_nulls)
    test_df = test_df.drop(columns=to_drop_nulls)
    
    # 3. Setup Features & Target
    # Sort by date to ensure TimeSeriesSplit works correctly
    train_df = train_df.sort_values(DATE_COL)
    test_df = test_df.sort_values(DATE_COL)

    X = train_df.drop(columns=[LABEL_COL]).set_index(DATE_COL).sort_index()
    y = train_df.set_index(DATE_COL)[LABEL_COL].sort_index()
    
    # 4. Pipeline Configuration
    indicators = [
        '5cm_soli_moist', 'mean_dew_point_temp', 'max_temp',
        'sea_level_pressure', 'potential_water_deficit','u10',
        'surface_pressure', '2m_temp', 'vapor_pressure_dificit',
    ]
    features_to_drop = [
        'max_temp', '2m_temp', '5cm_soli_moist', 'mean_dew_point_temp','dew_point_depression',
        'vapor_pressure_dificit','sea_level_pressure','evap_stress_index','surface_pressure'
    ]

    model_ensemble = build_ensemble_model()

    final_pipe = Pipeline([
            ("preprocessing", Pipeline([
                ("date_conversion", DateConverter(DATE_COL, is_index=True)),
                
                # NEW: Advanced Physics Features added here
                ("advanced_physics", AdvancedPhysicalFeatures(window=7)),
                
                ("anomaly_transformer", WeatherAnomalyTransformer(window=14, features=indicators)),
                ("feature_dropper", FeatureDropper(columns_to_drop=features_to_drop)),
                ("standardizer_2", DataStandardizer()),
                ("imputer", SimpleImputer(strategy="mean")),
                # ("feature_selection", SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))),
            ])),
            # ("model", model_ensemble)
            ("model", LGBMClassifier(verbose=-1, random_state=42))
    ])

    # 5. Cross-Validation Strategy
    # FIX: Changed to TimeSeriesSplit to prevent Data Leakage on rolling features
    cv_strategy = TimeSeriesSplit(n_splits=5) 
    # cv_strategy = StratifiedKFold(n_splits=5) # <--- This was causing the uncorrelated scores!
    
    scoring_metrics = {
        "accuracy": "accuracy",
        "f1": "f1"
    }

    # 6. Evaluation
    engine = EvaluationEngine(pipeline=final_pipe, cv_strategy=cv_strategy, metrics=scoring_metrics)
    results = engine.evaluate(X, y, return_y_pred=True)

    print("\n--- Performance Metrics ---")
    for m, val in results["metrics"].items():
        print(f"{m}: {val['mean']:.4f}")

    # 7. Final Training & Submission
    print("\nRetraining on full dataset...")
    final_pipe.fit(X, y)
    
    print("Generating predictions...")
    predictions = final_pipe.predict(test_df.set_index(DATE_COL))
    
    # Export
    out_dir = Path("submissions")
    out_dir.mkdir(exist_ok=True)
    
    submission = pd.DataFrame({DATE_COL: test_df[DATE_COL], LABEL_COL: predictions})
    csv_path = out_dir / "submission.csv"
    submission.to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path.resolve()}")

    # Zip
    zip_path = out_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="submission.csv")
    print(f"Saved Zip: {zip_path.resolve()}")

if __name__ == "__main__":
    main()

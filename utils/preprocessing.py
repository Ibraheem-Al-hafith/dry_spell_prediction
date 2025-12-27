import pandas as pd
import numpy as np
from typing import List, Optional, Any, Union
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

# --- 1. Standardizer with Feature Tracking ---

class DataStandardizer(BaseEstimator, TransformerMixin):
    """Wrapper for StandardScaler that preserves pandas DataFrame structure."""

    def __init__(self, scaler: Optional[StandardScaler] = None):
        self.scaler = scaler or StandardScaler()
        self.feature_names_in_: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DataStandardizer":
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.scaler.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")
        
        transformed_data = self.scaler.transform(X)
        return pd.DataFrame(
            transformed_data, 
            columns=self.feature_names_in_, 
            index=X.index
        )

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        if self.feature_names_in_ is None:
            raise RuntimeError("Transformer must be fitted first.")
        return self.feature_names_in_


# --- 2. Date Converter ---

class DateConverter(BaseEstimator, TransformerMixin):
    """Extracts cyclical and categorical features from a date column."""

    def __init__(self, date_column: str = "date", is_index: bool = False):
        self.date_column = date_column
        self.is_index = is_index
        self.feature_names_in_: List[str] = []
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DateConverter":
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")

        self.feature_names_in_ = X.columns.tolist()
        
        # Define new feature names programmatically
        base_cols = [col for col in self.feature_names_in_ if col != self.date_column]
        generated_cols = [
            "month", "day", "dayofweek", "weekofyear", 
            "day_month", "week_month", "day_of_year",
            "day_sin", "day_cos", "month_sin", "month_cos", 
            "week_sin", "week_cos"
        ]
        self.feature_names_out_ = base_cols + generated_cols
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")

        X_out = X.copy()
        
        # Resolve date series source
        if self.is_index:
            X_out[self.date_column] = X_out.index
            
        if self.date_column not in X_out.columns:
            raise KeyError(f"Column '{self.date_column}' not found in DataFrame.")
            
        date_series = pd.to_datetime(X_out[self.date_column])

        # Basic Components
        X_out["month"] = date_series.dt.month
        X_out["day"] = date_series.dt.day
        X_out["dayofweek"] = date_series.dt.dayofweek
        X_out['weekofyear'] = date_series.dt.isocalendar().week.astype(int)
        X_out['day_of_year'] = date_series.dt.dayofyear

        # Categorical Interactions
        X_out['day_month'] = pd.factorize(X_out['day'].astype(str) + '_' + X_out['month'].astype(str))[0]
        X_out['week_month'] = pd.factorize(X_out['weekofyear'].astype(str) + '_' + X_out['month'].astype(str))[0]

        # Cyclical Encodings (Sin/Cos)
        def encode_cyclical(data, max_val):
            return np.sin(2 * np.pi * data / max_val), np.cos(2 * np.pi * data / max_val)

        X_out['day_sin'], X_out['day_cos'] = encode_cyclical(X_out['day_of_year'], 365.25)
        X_out['month_sin'], X_out['month_cos'] = encode_cyclical(X_out['month'], 12)
        X_out['week_sin'], X_out['week_cos'] = encode_cyclical(X_out['weekofyear'], 52)

        # Cleanup
        if self.date_column in X_out.columns:
            X_out = X_out.drop(columns=[self.date_column])
            
        return X_out[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


# --- 3. Weather Anomaly Transformer ---

class WeatherAnomalyTransformer(BaseEstimator, TransformerMixin):
    """Generates rolling anomalies, velocity/acceleration of changes, and domain-specific indices."""

    def __init__(self, window: int = 30, z_threshold: float = 1.0, 
                date_col: str = 'date', features: Optional[List[str]] = None):
        self.window = window
        self.z_threshold = z_threshold
        self.date_col = date_col
        self.features = features
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> "WeatherAnomalyTransformer":
        self.feature_names_in_ = X.columns.tolist()
        
        # Auto-detect numeric features if not provided
        if self.features is None:
            self.numeric_features_ = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            self.numeric_features_ = self.features

        # Pre-compute statistics for Z-score
        self.means_ = X[self.numeric_features_].mean()
        self.stds_ = X[self.numeric_features_].std()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        X_out = X.copy()
        
        # Sort by date for correct rolling window calculation
        if self.date_col in X_out.columns:
            X_out = X_out.sort_values(self.date_col)
        
        flip_indicators = []

        for col in self.numeric_features_:
            if col not in X_out.columns:
                continue
                
            # Z-Score & Anomaly Indicator
            z_score = (X_out[col] - self.means_[col]) / (self.stds_[col] + 1e-6)
            rolling_z = z_score.rolling(window=self.window, min_periods=1).mean()
            X_out[f'{col}_anomaly_ind'] = (np.abs(rolling_z) > self.z_threshold).astype(int)

            # Velocity & Acceleration (Regime Shift Detection)
            velocity = rolling_z.diff(periods=3)
            acceleration = velocity.diff(periods=3)
            
            flip_name = f'{col}_flip_magnitude'
            X_out[flip_name] = acceleration.abs()
            flip_indicators.append(flip_name)

        # Domain Specific Indices
        self._add_global_indices(X_out, flip_indicators)
        self._add_atmospheric_indices(X_out)

        self.feature_names_out_ = X_out.columns.tolist()
        return X_out

    def _add_global_indices(self, df: pd.DataFrame, flip_cols: List[str]) -> None:
        """Calculates index of simultaneous feature flips."""
        if flip_cols:
            df['global_regime_shift_index'] = df[flip_cols].mean(axis=1)

    def _add_atmospheric_indices(self, df: pd.DataFrame) -> None:
        """Calculates physical weather indices."""
        # Handle typo fallback: dificit -> deficit
        vpd_col = 'vapor_pressure_dificit' if 'vapor_pressure_dificit' in df.columns else 'vapor_pressure_deficit'
        
        if vpd_col in df.columns and 'max_temp' in df.columns:
            df['evap_stress_index'] = df['max_temp'] * df[vpd_col]
        
        if '2m_temp' in df.columns and 'mean_dew_point_temp' in df.columns:
            df['dew_point_depression'] = df['2m_temp'] - df['mean_dew_point_temp']

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        check_is_fitted(self)
        return np.array(self.feature_names_out_, dtype=object)


# --- 4. Feature Dropper ---

class FeatureDropper(BaseEstimator, TransformerMixin):
    """Drops specified columns from the DataFrame."""

    def __init__(self, columns_to_drop: Optional[List[str]] = None):
        self.columns_to_drop = columns_to_drop if columns_to_drop is not None else []

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> "FeatureDropper":
        self.feature_names_in_ = X.columns.tolist()
        self.feature_names_out_ = [col for col in self.feature_names_in_ if col not in self.columns_to_drop]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        # Only drop columns that actually exist to avoid KeyErrors
        existing_cols_to_drop = [col for col in self.columns_to_drop if col in X.columns]
        return X.drop(columns=existing_cols_to_drop)

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        check_is_fitted(self)
        return np.array(self.feature_names_out_, dtype=object)


# --- 2. Advanced Physical Features (NEW) ---
class AdvancedPhysicalFeatures(BaseEstimator, TransformerMixin):
    """Engineers physics-based interaction features for drought detection.
    
    Adds:
    1. Hydro-Thermal Ratios (Heat / Moisture)
    2. Momentum/Gradients (Rate of drying)
    3. Cumulative Stress (Rolling sums)
    """
    def __init__(self, window: int = 7, eps: float = 1e-6):
        self.window = window
        self.eps = eps
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[Any] = None) -> "AdvancedPhysicalFeatures":
        self.feature_names_in_ = X.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        
        # --- A. Hydro-Thermal Scarcity Ratio ---
        # Logic: High Temp + Low Moisture = High Stress.
        # We use (Temp / (Moisture + epsilon)) to avoid division by zero.
        if '2m_temp' in X_out.columns and '5cm_soli_moist' in X_out.columns:
            X_out['hydro_thermal_scarcity'] = X_out['2m_temp'] / (X_out['5cm_soli_moist'] + self.eps)
        
        # --- B. Momentum (The "Flash" Speed) ---
        # How fast is the soil drying? (Negative difference = drying)
        if '5cm_soli_moist' in X_out.columns:
            X_out['soil_drying_momentum'] = X_out['5cm_soli_moist'].diff(periods=3).fillna(0)
        
        # --- C. Cumulative Stress (The "Memory") ---
        # 1. Cumulative Water Deficit (Sum of deficit over window)
        if 'potential_water_deficit' in X_out.columns:
            X_out[f'cum_water_deficit_{self.window}d'] = (
                X_out['potential_water_deficit'].rolling(window=self.window).sum().fillna(0)
            )
            
        # 2. Heat Accumulation (Sum of Max Temp)
        if 'max_temp' in X_out.columns:
            X_out[f'heat_accumulation_{self.window}d'] = (
                X_out['max_temp'].rolling(window=self.window).sum().fillna(0)
            )

        self.feature_names_out_ = X_out.columns.tolist()
        return X_out

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import train_test_split

class StableStratifiedSelector(BaseEstimator, TransformerMixin):
    def __init__(self, estimator, n_repeats=5, threshold="mean", random_state=42):
        self.estimator = estimator
        self.n_repeats = n_repeats
        self.threshold = threshold
        self.random_state = random_state

    def _get_threshold(self, importances):
        if isinstance(self.threshold, str):
            if self.threshold == "mean": return np.mean(importances)
            if self.threshold == "median": return np.median(importances)
        return float(self.threshold)

    def fit(self, X, y):
        self.feature_names_in_ = X.columns.tolist()
        rng = np.random.RandomState(self.random_state)
        
        all_importances = []

        # Stability loop: Repeat training multiple times
        for i in range(self.n_repeats):
            # 1. Stratified Resampling
            # We use train_test_split as a trick to get a stratified bootstrap
            X_samp, _, y_samp, _ = train_test_split(
                X, y, 
                train_size=0.8,      # Use 80% of data for each 'vote'
                stratify=y,          # CRUCIAL for unbalanced data
                random_state=rng.randint(0, 10000)
            )

            # 2. Fit Judge Estimator
            self.estimator.fit(X_samp, y_samp)

            # 3. Collect Importances
            if hasattr(self.estimator, "feature_importances_"):
                all_importances.append(self.estimator.feature_importances_)
            else:
                all_importances.append(np.abs(self.estimator.coef_).flatten())

        # 4. Average importances across repeats (Stability)
        self.importance_scores_ = np.mean(all_importances, axis=0)
        self.importance_std_ = np.std(all_importances, axis=0) # Useful for diagnostics
        
        cutoff = self._get_threshold(self.importance_scores_)
        self.support_mask_ = self.importance_scores_ >= cutoff
        self.feature_names_out_ = np.array(self.feature_names_in_)[self.support_mask_]
        
        return self

    def transform(self, X):
        check_is_fitted(self)
        return X.loc[:, self.support_mask_] if isinstance(X, pd.DataFrame) else X[:, self.support_mask_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_out_
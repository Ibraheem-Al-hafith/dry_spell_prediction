import pandas as pd
import numpy as np
from typing import List, Optional, Any, Set
from sklearn.base import BaseEstimator, TransformerMixin

class DataCleaner(BaseEstimator, TransformerMixin):
    """Transformer for dropping static and highly correlated features.

    Attributes:
        threshold (float): Pearson correlation threshold for dropping features.
        static_cols_ (List[str]): Columns with zero variance.
        correlated_cols_ (List[str]): Columns with high correlation.
        feature_names_in_ (List[str]): Names of features seen during fit.
        feature_names_out_ (List[str]): Names of features remaining after transform.
    """

    def __init__(self, threshold: float = 0.90):
        self.threshold = threshold
        self.static_cols_: List[str] = []
        self.correlated_cols_: List[str] = []
        self.feature_names_in_: List[str] = []
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DataCleaner":
        """Identifies columns to drop based on variance and correlation."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")

        self.feature_names_in_ = X.columns.tolist()

        # 1. Identify Static Features (Single unique value)
        self.static_cols_ = [col for col in X.columns if X[col].nunique() <= 1]

        # 2. Identify Correlated Features
        # Exclude static columns first to avoid division by zero/NaN in correlation
        remaining_df = X.drop(columns=self.static_cols_)
        
        if not remaining_df.empty:
            corr_matrix = remaining_df.corr().abs()
            
            # Select upper triangle of correlation matrix
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            
            # Find index of feature columns with correlation greater than threshold
            self.correlated_cols_ = [
                column for column in upper.columns 
                if any(upper[column] > self.threshold) # type: ignore
            ]

        # 3. Define Survivors
        dropped: Set[str] = set(self.static_cols_ + self.correlated_cols_)
        self.feature_names_out_ = [col for col in self.feature_names_in_ if col not in dropped]
        
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Removes the identified redundant features."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")
            
        return X[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """Returns the names of the features that remain after transformation."""
        return np.array(self.feature_names_out_, dtype=object)

if __name__ == "__main__":
    pass

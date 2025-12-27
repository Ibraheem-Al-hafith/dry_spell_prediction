import pandas as pd
import numpy as np
from typing import Dict, Any, Union, Callable, Optional
from sklearn.pipeline import Pipeline
from sklearn.model_selection import BaseCrossValidator, cross_validate
from sklearn.base import clone

class EvaluationEngine:
    """Architectural component for robust model cross-validation and diagnostics."""

    def __init__(
        self, 
        pipeline: Pipeline, 
        cv_strategy: BaseCrossValidator, 
        metrics: Dict[str, Union[str, Callable]]
    ):
        self.pipeline = pipeline
        self.cv_strategy = cv_strategy
        self.metrics = metrics

    def evaluate(
        self, 
        X: pd.DataFrame, 
        y: Union[pd.Series, np.ndarray],
        return_y_pred: bool = False
    ) -> Dict[str, Any]:
        """Performs cross-validation and optionally returns out-of-fold predictions."""
        
        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame.")

        output: Dict[str, Any] = {}

        try:
            # 1. Standard Cross-Validation
            cv_results = cross_validate(
                estimator=self.pipeline,
                X=X, y=y,
                cv=self.cv_strategy,
                scoring=self.metrics,
                n_jobs=-1
            )
            output["metrics"] = self._format_results(cv_results)

            # 2. Out-of-Fold (OOF) Predictions (if requested)
            if return_y_pred:
                output["y_pred"] = self._generate_oof_predictions(X, y)

            return output

        except Exception as e:
            raise RuntimeError(f"Evaluation failed: {str(e)}")

    def _generate_oof_predictions(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """Manually generates OOF predictions by iterating through CV splits."""
        y_pred_full = np.full(len(y), np.nan)
        
        # We need to handle index alignment carefully
        if isinstance(y, pd.Series):
            y_values = y.values
        else:
            y_values = y

        for train_idx, test_idx in self.cv_strategy.split(X, y_values):
            # Clone pipeline for isolation
            model_fold = clone(self.pipeline)
            
            # Slice data
            X_train, y_train = X.iloc[train_idx], y_values[train_idx]
            X_test = X.iloc[test_idx]

            # Fit and Predict
            model_fold.fit(X_train, y_train)
            y_pred_fold = model_fold.predict(X_test)
            
            # Assign to full array
            y_pred_full[test_idx] = y_pred_fold
            
        return y_pred_full

    def _format_results(self, raw_results: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Parses raw cross_validate output into an organized metric summary."""
        formatted_scores = {}
        for metric_name in self.metrics.keys():
            test_key = f"test_{metric_name}"
            if test_key in raw_results:
                scores = raw_results[test_key]
                formatted_scores[metric_name] = {
                    "mean": np.mean(scores),
                    "std": np.std(scores),
                    "raw": scores.tolist()
                }
        return formatted_scores

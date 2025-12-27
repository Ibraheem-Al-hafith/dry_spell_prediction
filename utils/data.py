import pandas as pd
from pathlib import Path
from functools import reduce
from typing import List, Optional, Union
from scipy.stats import trim_mean

"""
Data Loading Module

Handles the ingestion, cleaning, and merging of CSV files from the input directory.
"""

def extract_wind_features(file_path: Path) -> pd.DataFrame:
    """Extracts wind features from a specific CSV file format.

    Args:
        file_path (Path): Path to the wind data CSV.

    Returns:
        pd.DataFrame: Aggregated daily wind statistics.
    """
    # Use parse_dates to ensure valid_time is datetime
    wind_df = pd.read_csv(file_path, parse_dates=['valid_time']) # type: ignore
    
    # Normalize to date object
    wind_df['date'] = wind_df['valid_time'].dt.date
    
    # aggregate using trim_mean
    daily_wind_stats = (
        wind_df
        .groupby("date")["u10"]
        .apply(lambda x: trim_mean(x, 0.1))
        .reset_index()
    )
    return daily_wind_stats


def _load_single_csv(file: Path, merge_col: str) -> Optional[pd.DataFrame]:
    """Helper to load a single CSV, applying fallback logic if standard load fails."""
    try:
        # Attempt standard load
        df = pd.read_csv(filepath_or_buffer=file)
        df[merge_col] = pd.to_datetime(df[merge_col])
        
        df.name = file.stem # type: ignore
        return df

    except Exception as std_error:
        # Fallback: Try extracting wind features
        try:
            df = extract_wind_features(file)
            df.name = file.stem # type: ignore
            if merge_col in df.columns:
                df[merge_col] = pd.to_datetime(df[merge_col])
            return df
        except Exception as fallback_error:
            print(f"Failed to load {file.name}. Std Err: {std_error}, Fallback Err: {fallback_error}")
            return None


def load_csvs(directory: Path, merge_columns: str = "date") -> pd.DataFrame:
    """Load all CSV files from a directory and merge them into a single DataFrame.

    Args:
        directory (Path): The directory containing .csv files.
        merge_columns (str): The column name to merge on (default: 'date').

    Returns:
        pd.DataFrame: The combined dataset.
    """
    # Convert generator to list immediately to avoid consumption issues
    all_files = list(directory.glob("*.csv"))
    print(f"Found {len(all_files)} files in {directory}")

    df_list: List[pd.DataFrame] = []
    
    for file in all_files:
        df = _load_single_csv(file, merge_columns)
        if df is not None:
            df_list.append(df)

    print(f"Loaded {len(df_list)} files successfully.")

    if not df_list:
        raise ValueError("No DataFrames were loaded. Check directory path and file integrity.")

    # Define merge logic
    def df_merge_strategy(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        return pd.merge(
            left, 
            right, 
            on=merge_columns, 
            how="outer", 
            suffixes=('', f'_{getattr(right, "name", "right")}')
        )

    combined_df = reduce(df_merge_strategy, df_list)
    return combined_df

if __name__ == "__main__":
    data_dir = Path("./input_data/train")
    combined_data = load_csvs(data_dir)
    print("Combined DataFrame Head:")
    print(combined_data.head())
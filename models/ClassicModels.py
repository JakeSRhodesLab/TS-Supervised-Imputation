"""
Time‑Series Imputation Utilities
================================
A lightweight collection of imputation helpers that work with either
``pandas.DataFrame`` or ``numpy.ndarray`` inputs and always return the
same type they received.  Missing values are assumed to be encoded as
``np.nan``.

Dependencies
------------
- numpy >= 1.20
- pandas >= 1.5
- scipy >= 1.10   (for spline interpolation)
- scikit‑learn >= 1.2 (for :pyfunc:`knn_impute`)
- statsmodels >= 0.14  (for :pyfunc:`stl_impute`)

All public functions are imported into the top‑level namespace and are
listed in ``__all__`` for convenient ``from ts_impute import *`` usage.
"""
from __future__ import annotations

from typing import Literal, Tuple
from tslearn.metrics import cdist_dtw
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from statsmodels.tsa.seasonal import STL

__all__ = [
    "delete_missing",
    "constant_impute",
    "locf",
    "nocb",
    "mean_impute",
    "median_impute",
    "mode_impute",
    "rolling_impute",
    "linear_interpolate",
    "spline_interpolate",
    "knn_impute",
    "knn_impute_dtw",
    "stl_impute",
]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _to_dataframe(x) -> Tuple[pd.DataFrame, bool]:
    """Convert *x* to ``DataFrame``; return (df, is_df)."""
    if isinstance(x, pd.DataFrame):
        # Convert numeric columns to float to avoid dtype issues
        df = x.copy()
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            df[numeric_cols] = df[numeric_cols].astype(float)
        return df, True
    if isinstance(x, np.ndarray):
        if x.ndim == 1:
            df = pd.DataFrame(x, columns=["value"])
        else:
            df = pd.DataFrame(x)
        return df, False
    raise TypeError("Input must be a pandas DataFrame or a numpy ndarray.")


def _return(df: pd.DataFrame, is_df: bool):
    """Return *df* as DataFrame or ndarray depending on *is_df*."""
    if is_df:
        return df
    out = df.values
    return out.ravel() if out.shape[1] == 1 else out


# -----------------------------------------------------------------------------
# Basic deletion / constant
# -----------------------------------------------------------------------------

def delete_missing(x):
    """Remove any rows containing *NaN*."""
    df, is_df = _to_dataframe(x)
    return _return(df.dropna(), is_df)


def constant_impute(x, value=0):
    """Replace *NaN* with *value*."""
    df, is_df = _to_dataframe(x)
    return _return(df.fillna(value), is_df)


# -----------------------------------------------------------------------------
# Forward / backward fill
# -----------------------------------------------------------------------------

def locf(x):
    """Last Observation Carried Forward. If still missing at the start, fill backwards."""
    
    df, is_df = _to_dataframe(x)
    filled = df.ffill().bfill()
    return _return(filled, is_df)


def nocb(x):
    """Next Observation Carried Backward. If still missing at the end, fill forward."""
    
    df, is_df = _to_dataframe(x)
    filled = df.bfill().ffill()
    return _return(filled, is_df)


# -----------------------------------------------------------------------------
# Statistical imputations
# -----------------------------------------------------------------------------

def mean_impute(x):
    df, is_df = _to_dataframe(x)
    # Always impute as float
    df_float = df.astype(float)
    imputed = df_float.fillna(df_float.mean())
    return _return(imputed, is_df)

def median_impute(x):
    df, is_df = _to_dataframe(x)
    # Always impute as float
    df_float = df.astype(float)
    imputed = df_float.fillna(df_float.median())
    return _return(imputed, is_df)


def mode_impute(x):
    df, is_df = _to_dataframe(x)
    return _return(df.fillna(df.mode().iloc[0]), is_df)


def rolling_impute(
    x,
    window: int = 3,
    statistic: Literal["mean", "median", "max", "min"] = "mean",
):
    """Fill with a rolling statistic (default = mean).

    Parameters
    ----------
    window
        Size of the centered rolling window.
    statistic
        Aggregation to use: "mean", "median", "max", or "min".
    """
    df, is_df = _to_dataframe(x)

    if statistic == "mean":
        roll = df.rolling(window, min_periods=1).mean()
    elif statistic == "median":
        roll = df.rolling(window, min_periods=1).median()
    elif statistic == "max":
        roll = df.rolling(window, min_periods=1).max()
    elif statistic == "min":
        roll = df.rolling(window, min_periods=1).min()
    else:
        raise ValueError("Unsupported statistic.")

    return _return(df.fillna(roll), is_df)


# -----------------------------------------------------------------------------
# Interpolation methods
# -----------------------------------------------------------------------------

def linear_interpolate(x, **kwargs):
    """Linear interpolation along the index."""
    df, is_df = _to_dataframe(x)
    return _return(df.interpolate(method="linear", **kwargs), is_df)


def spline_interpolate(x, order: int = 3, **kwargs):
    """Spline interpolation of given *order* (cubic by default)."""
    df, is_df = _to_dataframe(x)
    return _return(df.interpolate(method="spline", order=order, **kwargs), is_df)


# -----------------------------------------------------------------------------
# KNN Imputation
# -----------------------------------------------------------------------------


# TODO: Make flexible with type of distance metric. Hopefully tie in DTW?
def knn_impute(x, n_neighbors: int = 5, weights: str = "uniform", reference_data=None):
    """
    KNN imputation with optional reference data for train/test separation.
    
    Parameters:
    -----------
    x : pd.DataFrame or np.ndarray
        Data to impute
    n_neighbors : int
        Number of neighbors to use
    weights : str
        Weighting scheme ('uniform' or 'distance')
    reference_data : pd.DataFrame or np.ndarray, optional
        Reference data to use for finding neighbors (for test data imputation)
    """
    df, is_df = _to_dataframe(x)
    
    # Store original shape and columns
    original_shape = df.shape
    original_columns = df.columns.copy()
    original_index = df.index.copy()
        
    # Handle columns with all NaN values by filling them with 0 first
    df_filled = df.copy()
    all_nan_cols = df_filled.columns[df_filled.isna().all()]
    if len(all_nan_cols) > 0:
        print(f"Warning: Found {len(all_nan_cols)} columns with all NaN values, filling with 0 for KNN")
        df_filled[all_nan_cols] = 0
    
    if reference_data is not None:
        # Use reference data for imputation (train/test separation)
        ref_df, _ = _to_dataframe(reference_data)
        
        # Handle all-NaN columns in reference data
        ref_all_nan_cols = ref_df.columns[ref_df.isna().all()]
        if len(ref_all_nan_cols) > 0:
            ref_df[ref_all_nan_cols] = 0
        
        # Fit imputer on reference data
        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
        imputer.fit(ref_df)
        
        # Transform the data to impute
        imputed_array = imputer.transform(df_filled)
    else:
        # Standard approach: fit and transform on the same data
        imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights)
        imputed_array = imputer.fit_transform(df_filled)
    
    # Ensure the output has the same shape as input
    if imputed_array.shape != original_shape:
        print(f"Warning: KNN output shape {imputed_array.shape} doesn't match input shape {original_shape}")
        # Pad or truncate to match original shape
        if imputed_array.shape[1] < original_shape[1]:
            # Pad with zeros if fewer columns
            padding = np.zeros((imputed_array.shape[0], original_shape[1] - imputed_array.shape[1]))
            imputed_array = np.hstack([imputed_array, padding])
        elif imputed_array.shape[1] > original_shape[1]:
            # Truncate if more columns
            imputed_array = imputed_array[:, :original_shape[1]]
    
    # Create DataFrame with original structure
    result_df = pd.DataFrame(imputed_array, columns=original_columns, index=original_index)
    
    return _return(result_df, is_df)

def knn_impute_dtw(x, n_neighbors: int = 5, weights: str = "uniform", reference_data=None):
    """
    KNN imputation using DTW distance between time series (rows).
    Only works for 2D arrays/dataframes (samples x timesteps).
    
    Parameters:
    -----------
    x : pd.DataFrame or np.ndarray
        Data to impute
    n_neighbors : int
        Number of neighbors to use
    weights : str
        Weighting scheme ('uniform' or 'distance')
    reference_data : pd.DataFrame or np.ndarray, optional
        Reference data to use for finding neighbors (for test data imputation)
    """
    # KNN imputation using DTW distances instead of Euclidean
    df, is_df = _to_dataframe(x)
    
    # Store original structure
    original_columns = df.columns.copy()
    original_index = df.index.copy()
    
    arr = df.values

    # Mask of missing values
    nan_mask = np.isnan(arr)

    # Handle columns with all NaN values
    all_nan_cols = np.all(nan_mask, axis=0)
    if np.any(all_nan_cols):
        print(f"Warning: Found {np.sum(all_nan_cols)} columns with all NaN values, filling with 0 for DTW KNN")
        arr[:, all_nan_cols] = 0
        nan_mask[:, all_nan_cols] = False

    if reference_data is not None:
        # Use reference data for finding neighbors (train/test separation)
        ref_df, _ = _to_dataframe(reference_data)
        ref_arr = ref_df.values
        
        # Handle all-NaN columns in reference data
        ref_all_nan_cols = np.all(np.isnan(ref_arr), axis=0)
        if np.any(ref_all_nan_cols):
            ref_arr[:, ref_all_nan_cols] = 0
        
        # Fill missing values in reference data for distance calculation
        ref_arr_filled = np.where(np.isnan(ref_arr), np.nanmean(ref_arr, axis=0), ref_arr)
        
        # Fill missing values in data to impute for distance calculation
        arr_filled = np.where(nan_mask, np.nanmean(arr, axis=0), arr)
        
        # Compute DTW distance matrix between data to impute and reference data
        dists = cdist_dtw(arr_filled, ref_arr_filled)
        
        # For each sample in data to impute, find k nearest neighbors in reference data
        imputed = arr.copy()
        for i in range(arr.shape[0]):
            nn_idx = np.argsort(dists[i])[:n_neighbors]
            for j in range(arr.shape[1]):
                if nan_mask[i, j]:
                    # Gather values from reference neighbors at this position
                    neighbor_vals = ref_arr[nn_idx, j]
                    valid_mask = ~np.isnan(neighbor_vals)
                    if np.any(valid_mask):
                        if weights == "uniform":
                            imputed[i, j] = np.nanmean(neighbor_vals[valid_mask])
                        elif weights == "distance":
                            # Inverse distance weighting
                            neighbor_dists = dists[i, nn_idx][valid_mask]
                            # Avoid division by zero
                            neighbor_dists = np.where(neighbor_dists == 0, 1e-8, neighbor_dists)
                            w = 1 / neighbor_dists
                            vals = neighbor_vals[valid_mask]
                            imputed[i, j] = np.sum(w * vals) / np.sum(w)
                        else:
                            raise ValueError("weights must be 'uniform' or 'distance'")
                    else:
                        # If all neighbors are NaN at this position, fallback to column mean
                        imputed[i, j] = np.nanmean(ref_arr[:, j])
    else:
        # Standard approach: use the same data for finding neighbors
        # Fill missing values for distance calculation only
        arr_filled = np.where(nan_mask, np.nanmean(arr, axis=0), arr)
        dists = cdist_dtw(arr_filled)

        # For each sample, find k nearest neighbors (excluding self)
        imputed = arr.copy()
        for i in range(arr.shape[0]):
            # Exclude self by setting its distance to inf
            dists[i, i] = np.inf
            nn_idx = np.argsort(dists[i])[:n_neighbors]
            for j in range(arr.shape[1]):
                if nan_mask[i, j]:
                    # Gather values from neighbors at this position
                    neighbor_vals = arr[nn_idx, j]
                    valid_mask = ~np.isnan(neighbor_vals)
                    if np.any(valid_mask):
                        if weights == "uniform":
                            imputed[i, j] = np.nanmean(neighbor_vals[valid_mask])
                        elif weights == "distance":
                            # Inverse distance weighting
                            neighbor_dists = dists[i, nn_idx][valid_mask]
                            # Avoid division by zero
                            neighbor_dists = np.where(neighbor_dists == 0, 1e-8, neighbor_dists)
                            w = 1 / neighbor_dists
                            vals = neighbor_vals[valid_mask]
                            imputed[i, j] = np.sum(w * vals) / np.sum(w)
                        else:
                            raise ValueError("weights must be 'uniform' or 'distance'")
                    else:
                        # If all neighbors are NaN at this position, fallback to column mean
                        imputed[i, j] = np.nanmean(arr[:, j])

    # Create DataFrame with original structure
    result_df = pd.DataFrame(imputed, columns=original_columns, index=original_index)
    return _return(result_df, is_df)


# -----------------------------------------------------------------------------
# STL‑based imputation
# -----------------------------------------------------------------------------

def stl_impute(x, period=None, robust=False, interpolate_method="linear"):
    """Correct STL-based imputation following standard methodology."""
    df, is_df = _to_dataframe(x)
    df = df.astype(float)
        
    for idx in df.index:
        series = df.loc[idx]
        
        if not series.isna().any():
            continue
            
        # Set period
        if period is None:
            period_val = max(2, int(np.round(len(series) / 12)))
        else:
            period_val = period
            
        if period_val >= len(series):
            period_val = max(2, len(series) // 2)
            
        try:
            # 1. STL decomposition
            stl = STL(series, period=period_val, robust=robust)
            res = stl.fit()
            
            # 2. Extract components
            trend = res.trend
            seasonal = res.seasonal
            residual = res.resid  # This is the key missing piece!
            
            # 3. Impute missing values in RESIDUAL component
            residual_imputed = residual.copy()
            residual_imputed = residual_imputed.interpolate(method=interpolate_method)
            
            # 4. Reconstruct: trend + seasonal + imputed_residual
            reconstructed = trend + seasonal + residual_imputed
            
            # 5. Fill missing values with reconstructed values
            imputed = series.copy()
            mask = imputed.isna()
            imputed.loc[mask] = reconstructed.loc[mask]
            
            # Final cleanup
            if imputed.isna().any():
                imputed = imputed.fillna(imputed.mean())
                
            df.loc[idx] = imputed
            
        except Exception as e:
            series_filled = series.fillna(series.mean())
            df.loc[idx] = series_filled
    
    df = df.fillna(df.mean())
    return _return(df, is_df)

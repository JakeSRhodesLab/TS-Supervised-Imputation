from sklearn.impute import KNNImputer
import pandas as pd
import numpy as np
from rfgap import RFGAP
from missingmetrics import missing_metrics
import warnings
from Experiments.colors import Colors

# Import the new model classes
from models.FreshPrince import FreshPRINCE_GAP
from models.RFGAP_Rocket import RFGAP_Rocket
from models.RDST import RDST_GAP
from models.QAUNT import QGAP
from models.Redcomets import REDCOMETS

from helpers import flatten_time_series

#----------------------------------------------------------------------------------#
#&<><><><><><><><><><><><><><><><><> Mean Impute <><><><><><><><><><><><><><><><><>#
#----------------------------------------------------------------------------------#

def stat_impute(df, statistic='mean', y=None):
    """
    Perform mean/median imputation on continuous variables and mode imputation on categorical variables.
    Works for both pandas DataFrame and numpy ndarray.

    Parameters
    ----------
    df : pd.DataFrame or np.ndarray
        The input data containing missing values to be imputed.
    y : pd.Series, np.ndarray, or None, optional
        A categorical feature to group the data by before imputation. If None, 
        imputation is performed on the entire DataFrame/array. Default is None.

    Returns
    -------
    pd.DataFrame or np.ndarray
        The data with missing values imputed. Continuous variables are 
        filled with the mean/median of the respective column, while categorical variables 
        are filled with the mode.
    """
    # If input is a numpy array, treat all columns as continuous
    if isinstance(df, np.ndarray):
        arr = df.copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        # Only support global imputation for numpy arrays
        if statistic == 'mean':
            col_means = np.nanmean(arr, axis=0)
            inds = np.where(np.isnan(arr))
            arr[inds] = np.take(col_means, inds[1])
        elif statistic == 'median':
            col_medians = np.nanmedian(arr, axis=0)
            inds = np.where(np.isnan(arr))
            arr[inds] = np.take(col_medians, inds[1])
        else:
            raise ValueError("Only 'mean' and 'median' supported for numpy arrays.")
        return arr

    # Otherwise, assume pandas DataFrame
    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns
    df_imp = df.copy()

    if y is None or (hasattr(y, "dtype") and y.dtype == 'float'):
        if len(continuous_features) > 0:
            if statistic == 'mean':
                df_imp[continuous_features] = df_imp[continuous_features].transform(
                    lambda x: x.fillna(x.mean() if not np.isnan(x.mean()) else 0.0)
                )
            elif statistic == 'median':
                df_imp[continuous_features] = df_imp[continuous_features].transform(
                    lambda x: x.fillna(x.median() if not np.isnan(x.median()) else 0.0)
                )
            df_imp[continuous_features] = df_imp[continuous_features].astype('float64')
        if len(other_features) > 0:
            df_imp[other_features] = df_imp[other_features].transform(lambda x: x.fillna(x.mode()[0]))
    else:
        if len(continuous_features) > 0:
            if statistic == 'mean':
                df_imp[continuous_features] = df_imp.groupby(y)[continuous_features].transform(
                    lambda x: x.fillna(x.mean() if not np.isnan(x.mean()) else 0.0)
                )
            elif statistic == 'median':
                df_imp[continuous_features] = df_imp.groupby(y)[continuous_features].transform(
                    lambda x: x.fillna(x.median() if not np.isnan(x.median()) else 0.0)
                )
            df_imp[continuous_features] = df_imp[continuous_features].astype('float64')
        if len(other_features) > 0:
            df_imp[other_features] = df_imp.groupby(y)[other_features].transform(lambda x: x.fillna(x.mode()[0]))

    return df_imp

#--------------------------------------------------------------------------------#
#&<><><><><><><><><><><><><><><><><> KNN Impute <><><><><><><><><><><><><><><><><>#
#--------------------------------------------------------------------------------#


def knn_impute(df, y = None, k = 5):

    """
    Perform K-Nearest Neighbors imputation on a DataFrame to fill missing values.

    Parameters:
    -----------
    df (pd.DataFrame):
        The input DataFrame containing missing values to be imputed.

    y (pd.Series or None, optional):
        A categorical feature to group the data by before imputation. 
        If None, imputation is performed on the entire DataFrame. Default is None.

    k (int, optional):
        The number of nearest neighbors to use for imputation. Default is 5.

    Returns:
    --------
    pd.DataFrame:
        The DataFrame with missing values imputed. The imputed values are filled 
        using KNN, with separate imputation for each group in 'y' if provided.
    """


    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns

    # Adjust k if there are fewer samples than neighbors needed
    actual_k = min(k, len(df) - 1) if len(df) > 1 else 1
    imputer = KNNImputer(n_neighbors = actual_k)

    if y is None or y.dtype == 'float':
        try:
            imputed = imputer.fit_transform(df)
            # Ensure the DataFrame has the correct shape and columns
            if imputed.shape[1] != len(df.columns):
                print(f"Warning: KNN imputation shape mismatch, falling back to median imputation")
                imputed = stat_impute(df, statistic='median')
            else:
                imputed = pd.DataFrame(imputed, index = df.index, columns = df.columns)
        except ValueError as e:
            print(f"Warning: KNN imputation failed ({e}), falling back to median imputation")
            imputed = stat_impute(df, statistic='median')


    else:
        # Apply imputation separately for each group in y
        groups = df.groupby(y)
        imputed_list = []
        
        for group_name, group_data in groups:
            # Adjust k for small groups
            group_k = min(actual_k, len(group_data) - 1) if len(group_data) > 1 else 1
            if group_k > 0:
                group_imputer = KNNImputer(n_neighbors = group_k)
                try:
                    imputed_group = group_imputer.fit_transform(group_data)
                    imputed_df = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
                except ValueError:
                    # Fall back to median imputation for this group
                    imputed_df = stat_impute(group_data, statistic='median')
            else:
                # Group too small for KNN, use median imputation
                imputed_df = stat_impute(group_data, statistic='median')
            imputed_list.append(imputed_df)
        
        # Concatenate all imputed groups and preserve the original index
        imputed = pd.concat(imputed_list).reindex(df.index)

    # For categorical variables
    imputed[other_features] = imputed[other_features].round().astype(int)

    # return pd.DataFrame(imputed, columns = df.columns)
    return imputed


#---------------------------------------------------------------------------------#
#&<><><><><><><><><><><><><><><><><> RF-GAP Iter <><><><><><><><><><><><><><><><><>#
#---------------------------------------------------------------------------------#

def proximity_impute_iteration( #TODO: Remove the complex 3d handling logic
    x, 
    missing, 
    proximities, 
    return_nonmissing=False, 
    x_test=None, 
    missing_test=None, 
    proximities_test=None
):
    """
    Perform a single iteration of imputation using proximity scores, 
    filtering by the missing mask and re-normalizing proximities.

    Parameters:
    -----------
    x (pd.DataFrame or np.ndarray):
        The input data with missing values that need to be imputed.

    missing (pd.DataFrame, pd.Series, or np.ndarray):
        A mask indicating missing values (True for missing, False for non-missing).

    proximities (np.ndarray):
        A matrix of proximity scores between rows.

    return_nonmissing (bool, optional):
        Whether to return both the imputed values for missing data and the original values for non-missing data. 

    Returns:
    --------
    pd.DataFrame, np.ndarray, or tuple:
        The imputed data, type matches input. If `return_nonmissing` is True, returns a tuple.
    """

    # Helper to check if input is DataFrame
    is_df = isinstance(x, pd.DataFrame)
    is_array = isinstance(x, np.ndarray)

    # Prepare copies for imputation
    if is_df:
        x_imputed = x.copy()
        if x_test is not None:
            x_test_imputed = x_test.copy()
        # Feature separation
        continuous_features = x.select_dtypes(include='float').columns
        other_features = x.select_dtypes(exclude='float').columns
    elif is_array:
        x_imputed = x.copy()
        if x_test is not None:
            x_test_imputed = x_test.copy()
        # For arrays, treat all float columns as continuous, int as categorical
        if x.ndim == 1:
            x = x.reshape(-1, 1)
            x_imputed = x_imputed.reshape(-1, 1)
        n_features = x.shape[1]
        # Guess types: float = continuous, int = categorical
        if hasattr(x, "dtype") and np.issubdtype(x.dtype, np.floating):
            continuous_idx = np.arange(n_features)
            categorical_idx = np.array([], dtype=int)
        else:
            # If mixed dtypes, try to infer per column
            continuous_idx = []
            categorical_idx = []
            for i in range(n_features):
                col = x[:, i]
                if np.issubdtype(col.dtype, np.floating):
                    continuous_idx.append(i)
                else:
                    categorical_idx.append(i)
            continuous_idx = np.array(continuous_idx)
            categorical_idx = np.array(categorical_idx)
    else:
        raise ValueError("x must be a pandas DataFrame or numpy ndarray.")

    # Impute continuous variables
    if is_df:
        if len(continuous_features) > 0:
            for feature in continuous_features:
                continuous_values = x[feature].values
                nonmissing_proximities = proximities * (~missing[feature]).astype(int).values
                normalized_proximities = normalize_rows(nonmissing_proximities)
                x_imputed[feature] = np.dot(normalized_proximities, continuous_values)
                if x_test is not None:
                    mask = (~missing[feature]).astype(int).values
                    # Ensure proper broadcasting for test data
                    if mask.ndim == 1:
                        mask_reshaped = mask.reshape(1, -1)
                    else:
                        mask_reshaped = mask
                    proximities_test_array = np.asarray(proximities_test)
                    nonmissing_test_proximities = proximities_test_array * mask_reshaped
                    normalized_test_proximities = normalize_rows(nonmissing_test_proximities)
                    x_test_imputed[feature] = np.dot(normalized_test_proximities, continuous_values)
    else:  # np.ndarray
        if x_imputed.ndim == 1:
            x_imputed = x_imputed.reshape(-1, 1)
        if x_test is not None and x_test.ndim == 1:
            x_test_imputed = x_test_imputed.reshape(-1, 1)
        if len(continuous_idx) > 0:
            for i in continuous_idx:
                continuous_values = x[:, i]
                # missing mask for this feature - handle different missing mask shapes
                if missing.ndim == 2:
                    mask_col = missing[:, i]
                elif missing.ndim == 3:
                    # For 3D missing mask, take the first dimension as samples
                    mask_col = missing[:, 0, i] if missing.shape[1] == 1 else missing[:, i, 0]
                else:
                    # 1D missing mask - apply to all features
                    mask_col = missing
                
                # Ensure mask_col has the right shape for broadcasting with proximities
                mask_col = mask_col.astype(bool)
                mask_broadcast = (~mask_col).astype(int)
                
                # Reshape mask to broadcast properly with proximities (n_samples, n_samples)
                if mask_broadcast.ndim == 1:
                    # Broadcast mask to match proximities shape
                    mask_broadcast = mask_broadcast.reshape(-1, 1)
                
                nonmissing_proximities = proximities * mask_broadcast
                normalized_proximities = normalize_rows(nonmissing_proximities)
                x_imputed[:, i] = np.dot(normalized_proximities, continuous_values)
                if x_test is not None:
                    # Handle missing_test mask for test data
                    if missing_test.ndim == 2:
                        mask_test = missing_test[:, i]
                    elif missing_test.ndim == 3:
                        # For 3D missing mask, take the first dimension as samples
                        mask_test = missing_test[:, 0, i] if missing_test.shape[1] == 1 else missing_test[:, i, 0]
                    else:
                        # 1D missing mask - apply to all features
                        mask_test = missing_test
                    
                    mask_test = mask_test.astype(bool)
                    mask_test_broadcast = (~mask_test).astype(int)
                    
                    # Reshape mask to broadcast properly with test proximities
                    if mask_test_broadcast.ndim == 1:
                        mask_test_broadcast = mask_test_broadcast.reshape(1, -1)
                    
                    proximities_test_array = np.asarray(proximities_test)
                    nonmissing_test_proximities = proximities_test_array * mask_test_broadcast
                    normalized_test_proximities = normalize_rows(nonmissing_test_proximities)
                    x_test_imputed[:, i] = np.dot(normalized_test_proximities, continuous_values)

    # Impute categorical variables
    if is_df:
        if len(other_features) > 0:
            for feature in other_features:
                try:
                    other_features_encode = pd.get_dummies(x_imputed[feature])
                    nonmissing_proximities = proximities * (~missing[feature]).astype(int).values
                    normalized_proximities = normalize_rows(nonmissing_proximities)
                    feature_imputed = np.argmax(np.dot(normalized_proximities, other_features_encode), axis=1)
                    x_imputed[feature] = feature_imputed
                    if x_test is not None:
                        # For test, use train encoding
                        mask = (~missing_test[feature]).astype(int).values
                        # Ensure proper broadcasting for test data
                        if mask.ndim == 1:
                            mask_reshaped = mask.reshape(-1, 1)
                        else:
                            mask_reshaped = mask
                        proximities_test_array = np.asarray(proximities_test)
                        nonmissing_test_proximities = proximities_test_array * mask_reshaped
                        normalized_test_proximities = normalize_rows(nonmissing_test_proximities)
                        feature_imputed_test = np.argmax(np.dot(normalized_test_proximities, other_features_encode), axis=1)
                        x_test_imputed[feature] = feature_imputed_test
                except Exception:
                    continue
    else:  # np.ndarray
        if len(categorical_idx) > 0:
            for i in categorical_idx:
                try:
                    # One-hot encode the column
                    col = x_imputed[:, i]
                    # Find unique categories, ignore nans
                    unique_cats = np.unique(col[~np.isnan(col)])
                    cat_map = {cat: idx for idx, cat in enumerate(unique_cats)}
                    # One-hot encode
                    onehot = np.zeros((x_imputed.shape[0], len(unique_cats)))
                    for row_idx, val in enumerate(col):
                        if not np.isnan(val) and val in cat_map:
                            onehot[row_idx, cat_map[val]] = 1
                    # missing mask for this feature - handle different missing mask shapes
                    if missing.ndim == 2:
                        mask_col = missing[:, i]
                    elif missing.ndim == 3:
                        # For 3D missing mask, take the first dimension as samples
                        mask_col = missing[:, 0, i] if missing.shape[1] == 1 else missing[:, i, 0]
                    else:
                        # 1D missing mask - apply to all features
                        mask_col = missing
                    
                    # Ensure mask_col has the right shape for broadcasting with proximities
                    mask_col = mask_col.astype(bool)
                    mask_broadcast = (~mask_col).astype(int)
                    
                    # Reshape mask to broadcast properly with proximities (n_samples, n_samples)
                    if mask_broadcast.ndim == 1:
                        # Broadcast mask to match proximities shape
                        mask_broadcast = mask_broadcast.reshape(-1, 1)
                    
                    nonmissing_proximities = proximities * mask_broadcast
                    normalized_proximities = normalize_rows(nonmissing_proximities)
                    imputed_onehot = np.dot(normalized_proximities, onehot)
                    feature_imputed = unique_cats[np.argmax(imputed_onehot, axis=1)]
                    x_imputed[:, i] = feature_imputed
                    if x_test is not None:
                        # Handle missing_test mask for test data
                        if missing_test.ndim == 2:
                            mask_test = missing_test[:, i]
                        elif missing_test.ndim == 3:
                            # For 3D missing mask, take the first dimension as samples
                            mask_test = missing_test[:, 0, i] if missing_test.shape[1] == 1 else missing_test[:, i, 0]
                        else:
                            # 1D missing mask - apply to all features
                            mask_test = missing_test
                        
                        mask_test = mask_test.astype(bool)
                        mask_test_broadcast = (~mask_test).astype(int)
                        
                        # Reshape mask to broadcast properly with test proximities
                        if mask_test_broadcast.ndim == 1:
                            mask_test_broadcast = mask_test_broadcast.reshape(-1, 1)
                        
                        proximities_test_array = np.asarray(proximities_test)
                        nonmissing_test_proximities = proximities_test_array * mask_test_broadcast
                        normalized_test_proximities = normalize_rows(nonmissing_test_proximities)
                        imputed_onehot_test = np.dot(normalized_test_proximities, onehot)
                        feature_imputed_test = unique_cats[np.argmax(imputed_onehot_test, axis=1)]
                        x_test_imputed[:, i] = feature_imputed_test
                except Exception:
                    continue

    # Return the result
    if return_nonmissing:
        if is_df:
            if x_test is not None:
                return (
                    x.mask(missing, x_imputed),
                    x.mask(~missing, x_imputed),
                    x_test.mask(missing_test, x_test_imputed)
                )
            return x.mask(missing, x_imputed), x.mask(~missing, x_imputed)
        else:
            # For arrays, return masked arrays (np.where)
            if x_test is not None:
                return (
                    np.where(missing, x_imputed, x),
                    np.where(~missing, x_imputed, x),
                    np.where(missing_test, x_test_imputed, x_test)
                )
            return np.where(missing, x_imputed, x), np.where(~missing, x_imputed, x)

    # Otherwise, return the imputed data
    if is_df:
        if x_test is not None:
            return x.mask(missing, x_imputed), x_test.mask(missing_test, x_test_imputed)
        return x.mask(missing, x_imputed)
    else:
        if x_test is not None:
            return np.where(missing, x_imputed, x), np.where(missing_test, x_test_imputed, x_test)
        return np.where(missing, x_imputed, x)

#-----------------------------------------------------------------------------------#
#&<><><><><><><><><><><><><><><><><> RF-GAP Impute <><><><><><><><><><><><><><><><><>#
#-----------------------------------------------------------------------------------#


def rfgap_impute(x, y, model='RFGAP', n_iters=10, initialization='median', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False, x_test=None, 
                 random_state=None, return_model=False, **kwargs):
    """
    Perform RF-GAP imputation on a DataFrame using a Random Forest-based approach over multiple iterations.

    Parameters:
    -----------
    x (pd.DataFrame):
        The input DataFrame containing missing values to be imputed.

    y (pd.Series or pd.DataFrame):
        The target variable (used for supervised learning during imputation).

    n_iters (int, optional):
        The number of iterations for the imputation process. Default is 10.

    initialization (str, optional):
        The method for initializing imputation. Options are 'mean', 'median', and 'knn'.
        Default is 'median'.

    global_initialization (bool, optional):
        If True, the initialization method is applied globally (to the entire DataFrame). 
        If False, initialization is applied per group defined by `y`. Default is True.

    numeric_metric (str, optional):
        The evaluation metric for continuous features during internal checks. Default is 'r2'.

    categorical_metric (str, optional):
        The evaluation metric for categorical features during internal checks. Default is 'f1'.

    internal_check (bool, optional):
        If True, the function performs internal checks and tracks metrics during each iteration. 
        Default is True.

    return_scores (bool, optional):
        If True, returns the imputations along with the associated scores. Default is False.

    return_multi_impute (bool, optional):
        If True, returns the list of imputations for each iteration. Default is False.

    x_test (pd.DataFrame, optional):
        The test set to impute using the trained RF-GAP model. Default is None.

    random_state (int, optional):
        Random state for reproducibility. Default is None.

    model (str, optional):
        The model to use for imputation. Options are:
        - 'RFGAP': Original RFGAP model (default)
        - 'FreshPRINCE': FreshPRINCE with TSFresh features
        - 'RFGAP_Rocket': RFGAP with Rocket transformation
        - 'RDST': Random Dilated Shapelet Transform
        - 'QGAP': Quantile-based approach
        - 'REDCOMETS': Random Enhanced Co-eye for Multivariate Time Series

    **kwargs:
        Additional arguments passed to the selected model.

    Returns:
    --------
    pd.DataFrame:
        The imputed DataFrame with missing values filled using the selected model.
        If `return_scores` is True, also returns a dictionary of the imputation scores (imputed_values, scores).
        If `return_multi_impute` is True, returns a list of imputations across iterations (imputed_values, multiple_imputations, scores).
    """
    if isinstance(x, np.ndarray) and x.ndim == 3:
        x = flatten_time_series(x)

    if return_multi_impute and not internal_check:
        raise ValueError("return_multi_impute is only supported when internal_check is enabled.")
    
    # Get missing data mask
    missing = get_missing(x)

    if x_test is not None:
        missing_test = get_missing(x_test)
    
    # Initialize the selected model for RF-GAP imputation
    model = model.upper()  # Convert to uppercase for case-insensitive comparison
    
    if model == 'RFGAP':
        rf = RFGAP(y=y, matrix_type='dense', random_state=random_state, oob_score=True, **kwargs)
    elif model == 'FRESHPRINCE':
        rf = FreshPRINCE_GAP(matrix_type='dense', random_state=random_state, **kwargs)
    elif model == 'RFGAP_ROCKET':
        rf = RFGAP_Rocket(random_state=random_state, **kwargs)
    elif model == 'RDST':
        rf = RDST_GAP(matrix_type='dense', random_state=random_state,  **kwargs)
    elif model == 'QGAP':
        rf = QGAP(y=y, matrix_type='dense', random_state=random_state,  **kwargs)
    elif model == 'REDCOMETS':
        rf = REDCOMETS(matrix_type='dense', random_state=random_state, **kwargs)
    elif model == "PFGAP":
        raise ValueError("PFGAP is not implemented yet")
        #TODO: Implement. rf = PFGAP(y=y, matrix_type='dense', random_state=random_state, **kwargs)
    else:
        raise ValueError(f"Unknown model '{model}'. Available models: RFGAP, FreshPRINCE, RFGAP_Rocket, RDST, QGAP, REDCOMETS")
    
    # Dictionary to store metrics during iterations
    scores = {
        'continuous': [],
        'categorical': [],
        'oob_scores': []
    }


    y_dtype = np.asarray(y).dtype

    if not global_initialization and np.issubdtype(y_dtype, np.floating):
        warnings.warn(
            "Regression targets detected are but 'global_initialization' is False. "
            "Cannot run initialization conditional on the response. "
            "Setting 'global_initialization' to True." 
        )

        global_initialization = True

    # Initialize the imputed DataFrame based on the chosen initialization method
    if initialization == 'mean':
        x_imputed = stat_impute(x, statistic = 'mean') if global_initialization else stat_impute(x, y = y, statistic = 'mean')

    elif initialization == 'median':
        x_imputed = stat_impute(x, statistic = 'median') if global_initialization else stat_impute(x, statistic = 'median', y = y)

    elif initialization == 'knn':
        x_imputed = knn_impute(x) if global_initialization else knn_impute(x, y)

    if x_test is not None:
        if initialization == 'mean':
            x_test_imputed = stat_impute(x_test, statistic = 'mean')

        elif initialization == 'median':
            x_test_imputed = stat_impute(x_test, statistic = 'median')

        elif initialization == 'knn':
            x_test_imputed = knn_impute(x_test)


    # Store initial imputation
    imputations = [x_imputed]

    # Perform iterative imputation
    for iteration in range(n_iters):
        try:
            rf.fit(x_imputed, y)
            
            if hasattr(rf, 'oob_score_'):
                scores['oob_scores'].append(rf.oob_score_)
            elif hasattr(rf, '_estimator'):
                scores['oob_scores'].append(rf._estimator.oob_score_)
            else:
                scores['oob_scores'].append(None)

            proximities = rf.get_proximities()

            if x_test is not None:
                proximities_test = rf.prox_extend(x_test_imputed)
                print(f"proximities_test shape: {proximities_test.shape}")
                
        except Exception as e:
            print(f"Error in iteration {iteration + 1}: {e}")
            raise

        # TODO: Check not working with regression data
        if internal_check:
            # Perform imputation using proximities and evaluate

            if x_test is not None:
                x_imputed, x_imputed_nonmissing, x_test_imputed = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing=True, x_test = x_test_imputed, missing_test = missing_test, proximities_test = proximities_test)

            else:
                x_imputed, x_imputed_nonmissing = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing=True)

            numeric_score, categorical_score = missing_metrics(
                x, x_imputed_nonmissing, ~missing, numeric_metric=numeric_metric, categorical_metric=categorical_metric
            )

            # Store evaluation scores
            scores['continuous'].append(numeric_score)
            scores['categorical'].append(categorical_score)
            imputations.append(x_imputed)

        else:
            # Just perform imputation without evaluation
            if x_test is not None:
                x_imputed, x_test_imputed = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing=False, x_test = x_test_imputed, missing_test = missing_test, proximities_test = proximities_test)

            x_imputed = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing=False)

    # Append final out-of-bag score
    if hasattr(rf, 'oob_score_'):
        scores['oob_scores'].append(rf.oob_score_)
    elif hasattr(rf, '_estimator'):
        scores['oob_scores'].append(rf._estimator.oob_score_)
    else:
        scores['oob_scores'].append(None)


    if internal_check:
        if not scores['continuous'][0]:
            overall_score = np.array(scores['categorical'])
        elif not scores['categorical'][0]:
            overall_score = np.array(scores['continuous'])
        else:
            overall_score = np.mean((scores['continuous'], scores['categorical']), axis=0)

        best_idx = np.argmax(overall_score)

        if return_multi_impute:
            if return_scores:
                return_values = [imputations[best_idx], imputations, scores]
                if x_test is not None:
                    return_values.append(x_test_imputed)
                return tuple(return_values)
            return imputations[best_idx], imputations

        if return_scores:
            return_values = [imputations[best_idx], scores]
            if x_test is not None:
                return_values.append(x_test_imputed)
            return tuple(return_values)

        if x_test is not None:
            if return_model:
                return imputations[best_idx], x_test_imputed, rf
            return imputations[best_idx], x_test_imputed
        return imputations[best_idx]

    if return_scores:
        return_values = [x_imputed, scores]
        if x_test is not None:
            return_values.append(x_test_imputed)
        return tuple(return_values)

    if x_test is not None:
        if return_model:
            return x_imputed, x_test_imputed, rf

        return x_imputed, x_test_imputed

    if return_model:
        return x_imputed, rf

    return x_imputed




#-----------------------------------------------------------------------------#
#&<><><><><><><><><><><><><><><><><> Helpers <><><><><><><><><><><><><><><><><>#
#-----------------------------------------------------------------------------#

def normalize_rows(matrix):
    """
    Normalize each row of a matrix by dividing each element in the row by the row's sum.

    Parameters
    ----------
    matrix : array-like
        A 2D matrix (e.g., numpy array or pandas DataFrame) where each row will be normalized.

    Returns
    -------
    np.ndarray
        A 2D array with the same shape as the input matrix, but with each row normalized.
        Rows with a sum of zero will be set to zero.
    """

    with np.errstate(divide='ignore', invalid='ignore'):
        row_sums = matrix.sum(axis=1, keepdims=True)
        return np.where(row_sums != 0, matrix / row_sums, 0)


def get_missing(df):
    """
    Identify missing values in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame in which missing values need to be identified.

    Returns
    -------
    pd.DataFrame
        A DataFrame of the same shape as the input `df`, where each cell contains a boolean
        value indicating whether the corresponding entry in the original DataFrame is missing (True)
        or not (False).
    """
    if isinstance(df, np.ndarray):
        return np.isnan(df)
    else:
        return df.isnull()

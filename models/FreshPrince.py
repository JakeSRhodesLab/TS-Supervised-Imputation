"""FreshPRINCEClassifier.

Pipeline classifier using the full set of TSFresh features and a
RotationForestClassifier.
"""

__maintainer__ = ["MatthewMiddlehurst"]
__all__ = ["FreshPRINCEClassifier"]

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from aeon.classification.base import BaseClassifier
try:
    from aeon.regression.base import BaseRegressor
except ImportError:
    # Fallback if regression base is not available
    BaseRegressor = BaseClassifier
    
from aeon.classification.sklearn import RotationForestClassifier
try:
    from aeon.classification.sklearn import RotationForestRegressor
except ImportError:
    try:
        from aeon.regression.sklearn import RotationForestRegressor
    except ImportError:
        # Use the classifier as fallback
        RotationForestRegressor = RotationForestClassifier
        
from aeon.transformations.collection.feature_based import TSFresh
from aeon.classification.feature_based import FreshPRINCEClassifier
try:
    from aeon.regression.feature_based import FreshPRINCERegressor
except ImportError:
    # Use classifier as fallback
    FreshPRINCERegressor = FreshPRINCEClassifier


from helpers import ProximityMixin  # Import the ProximityMixin

def rotation_forest_apply_and_oob_predict(self, X, y=None):
    """
    Apply the RotationForest to get both leaf indices and OOB predictions in one pass.
    
    Parameters
    ----------
    X : 2d ndarray or DataFrame of shape = [n_cases, n_attributes]
        The input data to apply to the trees.
    y : 1d ndarray of shape = [n_cases], optional
        The target labels/values. Required for OOB predictions.
        
    Returns
    -------
    leaf_matrix : np.ndarray
        A matrix where each row corresponds to a sample and each column corresponds
        to the leaf index of a tree in the ensemble.
    oob_predictions : np.ndarray or None
        Out-of-bag predictions for each sample (if y is provided).
    oob_probabilities : np.ndarray or None
        Out-of-bag prediction probabilities for each sample (if y is provided).
        For regression, this will be the same as oob_predictions.
    oob_counts : np.ndarray or None
        Number of OOB predictions for each sample (if y is provided).
    """
    if not hasattr(self, "_is_fitted") or not self._is_fitted:
        from sklearn.exceptions import NotFittedError
        raise NotFittedError(
            f"This instance of {self.__class__.__name__} has not "
            f"been fitted yet; please call `fit` first."
        )

    # Data preprocessing
    X_processed = self._check_X(X)
    X_processed = X_processed[:, self._useful_atts]
    X_processed = (X_processed - self._min) / self._ptp

    # Initialize results
    leaf_matrix = []
    oob_predictions = None
    oob_probabilities = None
    oob_counts = None
    
    if y is not None:
        n_samples = X.shape[0]
        is_regression = not hasattr(self, 'classes_') or len(np.unique(y)) > 10
        
        if is_regression:
            # For regression
            oob_predictions = np.zeros(n_samples, dtype=float)
            oob_probabilities = np.zeros(n_samples, dtype=float)  # Same as predictions for regression
        else:
            # For classification
            n_classes = len(np.unique(y))
            oob_predictions = np.zeros(n_samples, dtype=int)
            oob_probabilities = np.zeros((n_samples, n_classes))
        
        oob_counts = np.zeros(n_samples)

    # Process each tree
    for tree, pca, group in zip(self.estimators_, self._pcas, self._groups):
        # Transform the data using the PCA for this tree
        X_transformed = np.concatenate(
            [pca[i].transform(X_processed[:, group[i]]) for i in range(len(group))], axis=1
        )
        X_transformed = np.nan_to_num(
            X_transformed, False, 0, np.finfo(np.float32).max, np.finfo(np.float32).min
        )
        
        # Get leaf indices (always needed for proximities)
        leaf_indices = tree.apply(X_transformed)
        leaf_matrix.append(leaf_indices)
        
        # Get OOB predictions if y is provided
        if y is not None:
            # Get OOB indices using the proper method (same as RF-GAP)
            try:
                from sklearn.ensemble._forest import _generate_unsampled_indices
            except ImportError:
                from sklearn.ensemble.forest import _generate_unsampled_indices
            
            oob_indices = _generate_unsampled_indices(tree.random_state, n_samples, n_samples)
            
            if len(oob_indices) > 0:
                # Get predictions for OOB samples only
                oob_X = X_transformed[oob_indices]
                tree_predictions = tree.predict(oob_X)
                
                if is_regression:
                    # For regression
                    for i, oob_idx in enumerate(oob_indices):
                        oob_predictions[oob_idx] += tree_predictions[i]
                        oob_probabilities[oob_idx] += tree_predictions[i]  # Same as predictions
                        oob_counts[oob_idx] += 1
                else:
                    # For classification
                    tree_probabilities = tree.predict_proba(oob_X)
                    for i, oob_idx in enumerate(oob_indices):
                        oob_predictions[oob_idx] += tree_predictions[i]
                        oob_probabilities[oob_idx] += tree_probabilities[i]
                        oob_counts[oob_idx] += 1

    # Combine leaf indices from all trees into a single matrix
    leaf_matrix = np.column_stack(leaf_matrix)
    
    # Process OOB results if computed
    if y is not None and oob_counts is not None:
        # Average predictions and probabilities
        valid_oob = oob_counts > 0  # Samples that have OOB predictions
        if np.any(valid_oob):
            if is_regression:
                oob_predictions[valid_oob] = oob_predictions[valid_oob] / oob_counts[valid_oob]
                oob_probabilities[valid_oob] = oob_probabilities[valid_oob] / oob_counts[valid_oob]
            else:
                oob_predictions[valid_oob] = np.round(oob_predictions[valid_oob] / oob_counts[valid_oob]).astype(int)
                oob_probabilities[valid_oob] /= oob_counts[valid_oob].reshape(-1, 1)
    
    return leaf_matrix, oob_predictions, oob_probabilities, oob_counts

def rotation_forest_apply(self, X):
    """
    Apply the RotationForestClassifier to the input data and return the leaf indices.

    Parameters
    ----------
    X : 2d ndarray or DataFrame of shape = [n_cases, n_attributes]
        The input data to apply to the trees.

    Returns
    -------
    leaf_matrix : np.ndarray
        A matrix where each row corresponds to a sample and each column corresponds
        to the leaf index of a tree in the ensemble.
    """
    leaf_matrix, _, _, _ = rotation_forest_apply_and_oob_predict(self, X)
    return leaf_matrix

def rotation_forest_oob_predict(self, X, y):
    """
    Compute out-of-bag predictions for the RotationForestClassifier.
    
    Parameters
    ----------
    X : 2d ndarray or DataFrame of shape = [n_cases, n_attributes]
        The input data.
    y : 1d ndarray of shape = [n_cases]
        The target labels.
        
    Returns
    -------
    oob_predictions : np.ndarray
        Out-of-bag predictions for each sample.
    oob_probabilities : np.ndarray
        Out-of-bag prediction probabilities for each sample.
    """
    _, oob_predictions, oob_probabilities, _ = rotation_forest_apply_and_oob_predict(self, X, y)
    return oob_predictions, oob_probabilities

class FreshPRINCE_GAP(ProximityMixin):
    """
    Fresh Pipeline with RotatIoN forest Classifier/Regressor.

    This classifier/regressor simply transforms the input data using the TSFresh [1]_
    transformer with comprehensive features and builds a RotationForest
    estimator using the transformed data.

    Parameters
    ----------
    default_fc_parameters : str, default="comprehensive"
        Set of TSFresh features to be extracted, options are "minimal", "efficient" or
        "comprehensive".
    n_estimators : int, default=200
        Number of estimators for the RotationForest ensemble.
    base_estimator : BaseEstimator or None, default="None"
        Base estimator for the ensemble. By default, uses the sklearn
        `DecisionTreeClassifier` using entropy as a splitting measure.
    pca_solver : str, default="auto"
        Solver to use for the PCA ``svd_solver`` parameter in rotation forest. See the
        scikit-learn PCA implementation for options.
    verbose : int, default=0
        Level of output printed to the console (for information only).
    n_jobs : int, default=1
        The number of jobs to run in parallel for both `fit` and `predict`.
        ``-1`` means using all processors.
    chunksize : int or None, default=None
        Number of series processed in each parallel TSFresh job, should be optimised
        for efficient parallelisation.
    random_state : int, RandomState instance or None, default=None
        If `int`, random_state is the seed used by the random number generator;
        If `RandomState` instance, random_state is the random number generator;
        If `None`, the random number generator is the `RandomState` instance used
        by `np.random`.
    prox_method : str, default="rfgap"
        Proximity method to use.
    matrix_type : str, default="sparse"
        Type of matrix to use for proximities.
    triangular : bool, default=True
        Whether to use a triangular matrix for proximities.
    force_symmetric : bool, default=False
        Whether to force the proximity matrix to be symmetric.
    non_zero_diagonal : bool, default=False
        Whether to enforce a non-zero diagonal in the proximity matrix.
    class_weight : str, default='balanced'
        Class weighting strategy for classification tasks.
    use_regression : bool, default=False
        Whether to use regression instead of classification.
    """

    def __init__(
        self,
        default_fc_parameters="comprehensive",
        n_estimators=200,
        base_estimator=None,
        pca_solver="auto",
        verbose=0,
        n_jobs=1,
        chunksize=None,
        random_state=None,
        prox_method="rfgap",
        matrix_type="sparse",
        triangular=True,
        force_symmetric=False,
        non_zero_diagonal=False,
        class_weight='balanced', 
        use_regression=False
    ):
        # Store the regression flag first
        self.use_regression = use_regression
        
        # Initialize parent class based on regression flag
        if self.use_regression:
            try:
                self._parent_class = FreshPRINCERegressor(
                    default_fc_parameters=default_fc_parameters,
                    n_estimators=n_estimators,
                    base_estimator=base_estimator,
                    pca_solver=pca_solver,
                    verbose=verbose,
                    n_jobs=n_jobs,
                    chunksize=chunksize,
                    random_state=random_state
                )
            except:
                # Fallback to classifier if regressor not available
                self._parent_class = FreshPRINCEClassifier(
                    default_fc_parameters=default_fc_parameters,
                    n_estimators=n_estimators,
                    base_estimator=base_estimator,
                    pca_solver=pca_solver,
                    verbose=verbose,
                    n_jobs=n_jobs,
                    chunksize=chunksize,
                    random_state=random_state
                )
        else:
            self._parent_class = FreshPRINCEClassifier(
                default_fc_parameters=default_fc_parameters,
                n_estimators=n_estimators,
                base_estimator=base_estimator,
                pca_solver=pca_solver,
                verbose=verbose,
                n_jobs=n_jobs,
                chunksize=chunksize,
                random_state=random_state
            )
        
        self.default_fc_parameters = default_fc_parameters
        self.n_estimators = n_estimators
        self.base_estimator = base_estimator
        self.pca_solver = pca_solver

        self.verbose = verbose
        self.n_jobs = n_jobs
        self.chunksize = chunksize
        self.random_state = random_state

        # Proximity-related attributes
        self.prox_method = prox_method
        self.matrix_type = matrix_type
        self.triangular = triangular
        self.force_symmetric = force_symmetric
        self.non_zero_diagonal = non_zero_diagonal
        self.class_weight = class_weight
        self.n_cases_ = 0
        self.n_channels_ = 0
        self.n_timepoints_ = 0

        self._rotf = None
        self._tsfresh = None

        # Initialize base class attributes
        super().__init__()


    def fit(self, X, y, static=None):
        """Fit Classifier/Regressor to training data.

        Parameters
        ----------
        X : 3D np.ndarray or 2D pd.DataFrame
            The training data shape = (n_cases, n_channels, n_timepoints) or (n_cases, n_features).
        y : 1D np.ndarray
            The training labels/targets, shape = (n_cases).
        static : None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        self :
            Reference to self.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_cases, 1, n_features)
            if hasattr(X, 'values'):
                # It's a pandas DataFrame
                X = np.expand_dims(X.values, axis=1)
            else:
                # It's a numpy array
                X = np.expand_dims(X, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")

        # Determine if we should use regression based on target values
        
        # Fit the parent class to get the transformed data and base components
        self._parent_class.fit(X, y)
        
        # Extract the fitted components from parent class
        self._tsfresh = self._parent_class._tsfresh
        
        # Create appropriate rotation forest based on actual task type
        if self.use_regression:
            try:
                self._rotf = RotationForestRegressor(
                    n_estimators=self.n_estimators,
                    base_estimator=self.base_estimator,
                    pca_solver=self.pca_solver,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state
                )
            except:
                # Fallback to classifier if regressor not available
                self._rotf = RotationForestClassifier(
                    n_estimators=self.n_estimators,
                    base_estimator=self.base_estimator,
                    pca_solver=self.pca_solver,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state
                )
        else:
            self._rotf = RotationForestClassifier(
                n_estimators=self.n_estimators,
                base_estimator=self.base_estimator,
                pca_solver=self.pca_solver,
                n_jobs=self.n_jobs,
                random_state=self.random_state
            )

        # Transform the data
        X_t = self._tsfresh.transform(X)

        # Add static data to X_t if provided
        if static is not None:
            X_t = np.hstack([X_t, static])

        # Only upsample for classifier fitting, not for imputation/proximity or regression
        X_t_for_fit, y_for_fit = X_t, y
        if not self.use_regression and getattr(self, 'class_weight', None) == 'balanced':
            from sklearn.utils import resample
            Xy = np.hstack([X_t, np.array(y).reshape(-1, 1)]) #X_T is not a string... but Xy becomes one when y is a strring.
            classes, counts = np.unique(y, return_counts=True)
            max_count = counts.max()
            Xy_upsampled = []
            for cls in classes:
                Xy_cls = Xy[y == cls] #This is also strings
                Xy_cls_upsampled = resample(
                    Xy_cls, #This is also strings
                    replace=True,
                    n_samples=max_count,
                    random_state=self.random_state
                )
                Xy_upsampled.append(Xy_cls_upsampled)
            Xy_upsampled = np.vstack(Xy_upsampled)
            np.random.shuffle(Xy_upsampled)
            X_t_for_fit = Xy_upsampled[:, :-1] #XY Upsampled is also strings
            y_for_fit = Xy_upsampled[:, -1].astype(y.dtype)

        # THIS IS STRINGS IN HERE
        self._rotf.fit(X_t_for_fit, y_for_fit)

        #Implement custom built apply method
        self._rotf.apply = lambda X: rotation_forest_apply(self._rotf, X)

        self._estimator = self._rotf

        # From the proximity mixin
        self.prox_fit(X_t, None)

        # Compute OOB score for compatibility with RF-GAP imputation
        self._compute_oob_score(X_t, y)

        self.is_fitted = True

        return self

    def _compute_oob_score(self, X, y):
        """
        Compute out-of-bag score for the RotationForest.
        
        Parameters
        ----------
        X : 2d ndarray
            The transformed training data.
        y : 1d ndarray
            The training labels/targets.
        """
        try:
            # Compute both leaf indices and OOB predictions in one pass
            leaf_matrix, oob_predictions, oob_probabilities, oob_counts = rotation_forest_apply_and_oob_predict(self._rotf, X, y)
            
            # Store OOB predictions and probabilities for compatibility
            self.oob_prediction_ = oob_predictions
            
            # Compute OOB score - check if we have any valid OOB predictions
            # Use oob_counts to determine which samples have OOB predictions
            if oob_counts is not None and oob_predictions is not None:
                valid_oob = oob_counts > 0  # Samples that have OOB predictions
                
                if np.any(valid_oob):
                    if self.use_regression:
                        # For regression, use R2 score
                        self.oob_score_ = r2_score(y[valid_oob], oob_predictions[valid_oob])
                        self.oob_decision_function_ = oob_predictions  # For regression, just use predictions
                    else:
                        # For classification, use accuracy score
                        self.oob_score_ = accuracy_score(y[valid_oob], oob_predictions[valid_oob])
                        self.oob_decision_function_ = oob_probabilities if oob_probabilities is not None else oob_predictions
                else:
                    self.oob_score_ = 0.0
            else:
                self.oob_score_ = 0.0
                
        except Exception as e:
            # If OOB computation fails, set a default value
            self.oob_score_ = 0.0
            self.oob_prediction_ = np.zeros_like(y)
            if self.use_regression:
                self.oob_decision_function_ = np.zeros_like(y)
            else:
                self.oob_decision_function_ = np.zeros((len(y), len(np.unique(y))))

    def predict(self, X, static=None):
        """
        Predict class labels/values for samples in X, optionally using static features.

        Parameters
        ----------
        X : 3D or 2D np.ndarray or 2D pd.DataFrame
            The input data shape = (n_cases, n_channels, n_timepoints) or (n_cases, n_features).
        static : None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        y_pred : np.ndarray
            Predicted class labels/values.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_cases, 1, n_features)
            if hasattr(X, 'values'):
                # It's a pandas DataFrame
                X = np.expand_dims(X.values, axis=1)
            else:
                # It's a numpy array
                X = np.expand_dims(X, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")

        # Transform X using the fitted TSFresh transformer
        if self._tsfresh is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        X_t = self._tsfresh.transform(X)

        # Add static data to X_t if provided
        if static is not None:
            X_t = np.hstack([X_t, static])

        # Use the fitted estimator to predict
        return self._estimator.predict(X_t)

    def prox_extend(self, X, static=None):
        """
        Get proximities for samples in X, optionally using static features.

        Parameters
        ----------
        X : 3D or 2D np.ndarray or 2D pd.DataFrame
            The input data shape = (n_cases, n_channels, n_timepoints) or (n_cases, n_features).
        static : None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        np.ndarray
            Proximity matrix for the input data.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_cases, 1, n_features)
            if hasattr(X, 'values'):
                # It's a pandas DataFrame
                X = np.expand_dims(X.values, axis=1)
            else:
                # It's a numpy array
                X = np.expand_dims(X, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")

        # Transform X using the fitted TSFresh transformer
        if self._tsfresh is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        X_t = self._tsfresh.transform(X)

        # Add static data to X_t if provided
        if static is not None:
            X_t = np.hstack([X_t, static])

        # Get proximities using the parent class's prox_extend method
        return super().prox_extend(X_t)
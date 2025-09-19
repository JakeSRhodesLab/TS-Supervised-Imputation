"""Random Dilated Shapelet Transform (RDST) Classifier.

A Random Dilated Shapelet Transform classifier pipeline that simply performs a random
shapelet dilated transform and builds (by default) a ridge classifier on the output.
"""

import sys
sys.path.insert(0, '/yunity/arusty/PF-GAP')

__maintainer__ = ["baraline"]
__all__ = ["RDSTClassifier"]

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from helpers import ProximityMixin

from aeon.base._base import _clone_estimator
from aeon.transformations.collection.shapelet_based import (
    RandomDilatedShapeletTransform,
)
from aeon.classification.shapelet_based import RDSTClassifier
try:
    from aeon.regression.shapelet_based import RDSTRegressor
except ImportError:
    # Use classifier as fallback
    RDSTRegressor = RDSTClassifier



class RDST_GAP(ProximityMixin):
    """
    A random dilated shapelet transform (RDST) classifier/regressor.

    Implementation of the random dilated shapelet transform classifier/regressor pipeline
    along the lines of [1]_, [2]_. Transforms the data using the
    `RandomDilatedShapeletTransform` and then builds a classifier/regressor
    with standard scaling.

    Parameters
    ----------
    max_shapelets : int, default=10000
        The maximum number of shapelets to keep for the final transformation.
        A lower number of shapelets can be kept if alpha similarity has discarded the
        whole dataset.
    shapelet_lengths : array, default=None
        The set of possible lengths for shapelets. Each shapelet length is uniformly
        drawn from this set. If None, the shapelet length will be equal to
        min(max(2,n_timepoints//2),11).
    proba_normalization : float, default=0.8
        This probability (between 0 and 1) indicates the chance of each shapelet to be
        initialized such as it will use a z-normalized distance, inducing either scale
        sensitivity or invariance. A value of 1 would mean that all shapelets will use
        a z-normalized distance.
    threshold_percentiles : array, default=None
        The two perceniles used to select the threshold used to compute the Shapelet
        Occurrence feature. If None, the 5th and the 10th percentiles (i.e. [5,10])
        will be used.
    alpha_similarity : float, default=0.5
        The strength of the alpha similarity pruning. The higher the value, the fewer
        common indexes with previously sampled shapelets are allowed when sampling a
        new candidate with the same dilation parameter. It can cause the number of
        sampled shapelets to be lower than max_shapelets if the whole search space has
        been covered. The default is 0.5, and the maximum is 1. Values above it have
        no effect for now.
    use_prime_dilations : bool, default=False
        If True, restricts the value of the shapelet dilation parameter to be prime
        values. This can greatly speed-up the algorithm for long time series and/or
        short shapelet lengths, possibly at the cost of some accuracy.
    estimator : BaseEstimator or None, default=None
        Base estimator for the ensemble, can be supplied a sklearn `BaseEstimator`. If
        `None` a default classifier/regressor is used with standard scaling.
    save_transformed_data : bool, default=False
        If True, the transformed training dataset for all classifiers will be saved.
    class_weight{“balanced”, “balanced_subsample”}, dict or list of dicts, default=None
        Only applies if estimator is None, and the default is used.
        From sklearn documentation:
        If not given, all classes are supposed to have weight one.
        The "balanced" mode uses the values of y to automatically adjust weights
        inversely proportional to class frequencies in the input data as
        n_samples / (n_classes * np.bincount(y))
        The "balanced_subsample" mode is the same as "balanced" except that weights
        are computed based on the bootstrap sample for every tree grown.
        For multi-output, the weights of each column of y will be multiplied.
        Note that these weights will be multiplied with sample_weight (passed through
        the fit method) if sample_weight is specified.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both ``fit`` and ``predict``.
        `-1` means using all processors.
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
    use_regression : bool, default=False
        Whether to use regression instead of classification.

    Attributes
    ----------
    classes_ : list
        The unique class labels in the training set. Only set for classification tasks.
    n_classes_ : int
        The number of unique classes in the training set. Only set for classification tasks.
    transformed_data_ : list of shape (n_estimators) of ndarray
        The transformed training dataset for all estimators. Only saved when
        ``save_transformed_data`` is `True`.

    See Also
    --------
    RandomDilatedShapeletTransform : The randomly dilated shapelet transform.
    ExtraTreesClassifier/ExtraTreesRegressor : The default estimator used.

    References
    ----------
    .. [1] Antoine Guillaume et al. "Random Dilated Shapelet Transform: A New Approach
       for Time Series Shapelets", Pattern Recognition and Artificial Intelligence.
       ICPRAI 2022.
    .. [2] Antoine Guillaume, "Time series classification with shapelets: Application
       to predictive maintenance on event logs", PhD Thesis, University of Orléans,
       2023.


    Examples
    --------
    >>> from aeon.classification.shapelet_based import RDSTClassifier
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> clf = RDSTClassifier(
    ...     max_shapelets=10
    ... )
    >>> clf.fit(X_train, y_train)
    RDSTClassifier(...)
    >>> y_pred = clf.predict(X_test)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:unequal_length": True,
        "capability:multithreading": True,
        "X_inner_type": ["np-list", "numpy3D"],
        "algorithm_type": "shapelet",
    }

    def __init__(
        self,
        prox_method = "rfgap",
        matrix_type = "sparse",
        triangular = True,
        force_symmetric = False,
        non_zero_diagonal = False,
        use_regression = False,
        **kwargs) -> None:

        # Store the regression flag first
        self.use_regression = use_regression
        
        # Initialize parent class based on regression flag
        if self.use_regression:
            try:
                self._parent_class = RDSTRegressor(**kwargs)
            except:
                # Fallback to classifier if regressor not available
                self._parent_class = RDSTClassifier(**kwargs)
        else:
            self._parent_class = RDSTClassifier(**kwargs)

        # Set up proximity parameters
        self.prox_method = prox_method
        self.matrix_type = matrix_type
        self.triangular  = triangular
        self.non_zero_diagonal = non_zero_diagonal
        self.force_symmetric = force_symmetric

        # Store other parameters for later use
        for key, value in kwargs.items():
            setattr(self, key, value)

        super().__init__()

    def fit(self, X, y, static = None):
        """Fit Classifier/Regressor to training data.

        Parameters
        ----------
        X: np.ndarray shape (n_cases, n_channels, n_timepoints) or (n_cases, n_features)
            The training input samples.
        y: array-like or list
            The class labels/target values for samples in X.
        static: None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        self :
            Reference to self.

        Notes
        -----
        Changes state by creating a fitted model that updates attributes
        ending in "_".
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
        # Fit the parent class to get the transformed data and base components
        self._parent_class.fit(X, y)
        
        # Extract the fitted components from parent class
        self._transformer = self._parent_class._transformer
        
        # Create appropriate estimator based on actual task type
        if self.use_regression:
            # For regression
            self._estimator = _clone_estimator(
                (
                    ExtraTreesRegressor(
                        n_estimators=200,
                        max_features=0.1,
                        random_state=getattr(self, 'random_state', None),
                        bootstrap=True,
                        oob_score=True 
                    )
                    if getattr(self, 'estimator', None) is None
                    else getattr(self, 'estimator')
                ),
                getattr(self, 'random_state', None),
            )
        else:
            # For classification
            self._estimator = _clone_estimator(
                (
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_features=0.1,
                        criterion="entropy",
                        class_weight=getattr(self, 'class_weight', None),
                        random_state=getattr(self, 'random_state', None),
                        bootstrap=True,
                        oob_score=True 
                    )
                    if getattr(self, 'estimator', None) is None
                    else getattr(self, 'estimator')
                ),
                getattr(self, 'random_state', None),
            )

        X_t = self._transformer.transform(X)

        #Add static data to X
        if static is not None:
            X_t = np.hstack([X_t, static]) 

        if getattr(self, 'save_transformed_data', False):
            self.transformed_data_ = X_t

        self._estimator.fit(X_t, y)

        #From the proximity mixin
        self.prox_fit(X_t, None)

        # Compute OOB score for compatibility
        self._compute_oob_score(X_t, y)

        self.is_fitted = True

        return self

    def _compute_oob_score(self, X, y):
        """
        Compute out-of-bag score for the estimator.
        
        Parameters
        ----------
        X : 2d ndarray
            The transformed training data.
        y : 1d ndarray
            The training labels/targets.
        """
        try:
            if hasattr(self._estimator, 'oob_score_'):
                self.oob_score_ = self._estimator.oob_score_
            else:
                # Fallback computation
                if self.use_regression:
                    self.oob_score_ = r2_score(y, self._estimator.predict(X))
                else:
                    self.oob_score_ = accuracy_score(y, self._estimator.predict(X))
        except Exception as e:
            # If OOB computation fails, set a default value
            self.oob_score_ = 0.0

    def predict(self, X, static=None):
        """Predict class labels/values for samples in X, optionally using static features.

        Parameters
        ----------
        X: np.ndarray shape (n_cases, n_channels, n_timepoints) or (n_cases, n_features)
            The input samples.
        static: None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        y_pred : array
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
        
        # Check if model has been fitted
        if not hasattr(self, '_transformer') or self._transformer is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        X_t = self._transformer.transform(X)
        if static is not None:
            X_t = np.hstack([X_t, static])
        return self._estimator.predict(X_t)
    
    def prox_extend(self, X_test, static=None):
        """Get the proximities for the test data.

        Parameters
        ----------
        X_test : np.ndarray shape (n_cases, n_channels, n_timepoints) or (n_cases, n_features)
            The test data.
        static: None or array-like, default=None
            The static features for samples in X.

        Returns
        -------
        np.ndarray
            The proximities for the test data.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X_test, 'shape') and len(X_test.shape) == 2:
            # Convert DataFrame to 3D format: (n_cases, 1, n_features)
            if hasattr(X_test, 'values'):
                # It's a pandas DataFrame
                X_test = np.expand_dims(X_test.values, axis=1)
            else:
                # It's a numpy array
                X_test = np.expand_dims(X_test, axis=1)
        elif X_test.ndim == 2:
            X_test = np.expand_dims(X_test, axis=1)
        elif X_test.ndim != 3:
            raise ValueError(f"X_test must be 2D or 3D, but got {X_test.ndim} dimensions.")
        
        # Check if model has been fitted
        if not hasattr(self, '_transformer') or self._transformer is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
            
        # Transform the time series data using shapelet transform
        X_test_transformed = self._transformer.transform(X_test)

        # Append Static features to the transformed data
        if static is not None:
            X_test_transformed = np.hstack([X_test_transformed, static])

        # Get the proximities for the test data
        return super().prox_extend(X_test_transformed)

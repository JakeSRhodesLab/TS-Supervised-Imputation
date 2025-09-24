"""Random EnhanceD Co-eye for Multivariate Time Series (RED CoMETS).

Ensemble of symbolically represented time series using random forests as the base
classifier/regressor.
"""

__maintainer__ = ["zy18811"]
__all__ = ["REDCOMETS"]

from collections import Counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from scipy import sparse
from helpers import ProximityMixin

from aeon.classification.base import BaseClassifier
try:
    from aeon.regression.base import BaseRegressor
except ImportError:
    BaseRegressor = None
from aeon.transformations.collection import Normalizer
from aeon.transformations.collection.dictionary_based import SAX, SFA
from aeon.utils.validation._dependencies import _check_soft_dependencies


class REDCOMETS(ProximityMixin):
    """
    Random EnhanceD Co-eye for Multivariate Time Series (RED CoMETS).

    Ensemble of symbolically represented time series using random forests as the base
    classifier/regressor as described in [1]_. Based on Co-eye [2]_.

    Parameters
    ----------
    variant : int, default=3
        RED CoMETS variant to use from {1, 2, 3, 4, 5, 6, 7, 8, 9} to use as per [1]_.
        Defaults to RED CoMETS-3. Variants 4-9 only support multivariate problems.
    perc_length : int or float, default=5
        Percentage of time series length used to determinne number of lenses during
        pair selection.
    n_trees : int, default=100
        Number of trees used by each random forest sub-classifier/regressor.
    random_state : int, RandomState instance or None, default=None
        If ``int``, random_state is the seed used by the random number generator;
        If ``RandomState`` instance, ``random_state`` is the random number generator;
        If ``None``, the random number generator is the ``RandomState`` instance used
        by ``np.random``.
    n_jobs : int, default=1
        The number of jobs to run in parallel for both `fit` and `predict`.
        ``-1`` means using all processors.
    parallel_backend : str, ParallelBackendBase instance or None, default=None
        Specify the parallelisation backend implementation in joblib,
        if ``None`` a 'prefer' value of "threads" is used by default.
        Valid options are "loky", "multiprocessing", "threading" or a custom backend.
        See the joblib Parallel documentation for more details.
    prox_method : str, default="rfgap"
        Proximity method to use.
    matrix_type : str, default="dense"
        Type of matrix to use for proximities.
    triangular : bool, default=True
        Whether to use a triangular matrix for proximities.
    force_symmetric : bool, default=False
        Whether to force the proximity matrix to be symmetric.
    non_zero_diagonal : bool, default=False
        Whether to enforce a non-zero diagonal in the proximity matrix.
    class_weight : str or dict, default='balanced'
        Class weight parameter for RandomForest estimators (only applies to classification).
    use_regression : bool, default=False
        Whether to use regression instead of classification.

    Attributes
    ----------
    n_classes_ : int
        The number of classes. Only set for classification tasks.
    classes_ : list
        The unique class labels. Only set for classification tasks.

    See Also
    --------
    SAX, SFA

    Notes
    -----
    Adapted from the implementation at https://github.com/zy18811/RED-CoMETS

    References
    ----------
    .. [1] Luca A. Bennett and Zahraa S. Abdallah, "RED CoMETS: An Ensemble Classifier
       for Symbolically Represented Multivariate Time Series." In proceedings of the
       8th Workshop on Advanced Analytics and Learning on Temporal Data (AALTD 2023).
    .. [2] Zahraa S. Abdallah and Mohamed Medhat Gaber, "Co-eye: a multi-resolution
       ensemble classifier for symbolically approximated time series."
       Machine Learning (2020).

    Examples
    --------
    >>> from aeon.classification.dictionary_based import REDCOMETS
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> clf = REDCOMETS()  # doctest: +SKIP
    >>> clf.fit(X_train, y_train)  # doctest: +SKIP
    REDCOMETS(...)
    >>> y_pred = clf.predict(X_test)  # doctest: +SKIP
    """

    _tags = {
        "python_dependencies": "imblearn",
        "capability:multivariate": True,
        "capability:multithreading": True,
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        variant=3,
        perc_length=5,
        n_trees=100,
        random_state=None,
        n_jobs=1,
        parallel_backend=None,
        static=None, 
        debug_mode=False,

        #ProxityMixin parameters
        prox_method = "rfgap",
        matrix_type = "dense",
        triangular = True,
        force_symmetric = False,
        non_zero_diagonal = False,
        class_weight='balanced',
        use_regression=False

    ):
        assert variant in [1, 2, 3, 4, 5, 6, 7, 8, 9]
        self.variant = variant

        assert 0 < perc_length <= 100
        self.perc_length = perc_length

        self.n_trees = n_trees

        self.random_state = random_state
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend

        self._n_channels = None
        self.static = static
        self.debug_mode = debug_mode

        # ProximityMixin parameters
        self.prox_method = prox_method
        self.matrix_type = matrix_type
        self.triangular  = triangular
        self.non_zero_diagonal = non_zero_diagonal
        self.force_symmetric = force_symmetric
        self.class_weight = class_weight
        self.use_regression = use_regression
        
        # # Set up parent class delegation
        # if use_regression and BaseRegressor is not None:
        #     self._parent = BaseRegressor()
        # else:
        #     self._parent = BaseClassifier()
        
        super().__init__()

    def _prepare_static(self, X):
        static = np.asarray(self.static)
        # If the transformed X has extra columns, pad static by cloning the minority class features.
        col_diff = X.shape[0] - static.shape[0]
        if col_diff > 0:  # Test this for many different cases
            # Identify the minority class
            unique, counts = np.unique(static[:, -1], return_counts=True)
            minority_class = unique[np.argmin(counts)]
            
            # Clone rows belonging to the minority class
            minority_rows = static[static[:, -1] == minority_class]
            if len(minority_rows) == 0:
                raise ValueError("No rows found for the minority class to clone.")
            
            # Repeat the minority rows to match the required number of rows
            cloned_rows = np.tile(minority_rows, (col_diff // len(minority_rows) + 1, 1))[:col_diff]
            static = np.vstack([static, cloned_rows])

        if static.shape[0] == X.shape[0]:
            return static
        elif static.shape[0] == 1:
            return np.tile(static, (X.shape[0], 1)) 
        else:
            raise ValueError(
                f"Static feature array has {static.shape[0]} rows but expected {X.shape[0]}"
            )

    def fit(self, X, y, static=None):
        """Fit Classifier to training data.

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints) or 2D DataFrame.
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            The class labels.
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
            
        # Store static features if provided
        if static is not None:
            self.static = static
        # Call the internal fit method
        self._fit(X, y)
        self.is_fitted = True
        # Set the oob_score_ attribute for compatibility with RF-GAP imputation
        self.oob_score_ = self.get_ensemble_oob_score()
        return self

    def _fit(self, X, y):
        """Build a REDCOMETS classifier from the training set (X, y).

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The training data.
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            The class labels.

        Returns
        -------
        self :
            Reference to self.
        """
        # Set the classes_ and n_classes_ attributes (required for classification prediction)
        if not self.use_regression:
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
        
        self.trained_data = X
        self._n_channels = X.shape[1]

        if self._n_channels == 1:  # Univariate
            assert self.variant in [1, 2, 3]
            (
                self.sfa_transforms,
                self.sfa_clfs,
                self.sax_transforms,
                self.sax_clfs,
            ) = self._build_univariate_ensemble(np.squeeze(X), y)
        else:  # Multivariate

            if self.variant in [1, 2, 3]:  # Concatenate
                X_concat = X.reshape(*X.shape[:-2], -1)
                (
                    self.sfa_transforms,
                    self.sfa_clfs,
                    self.sax_transforms,
                    self.sax_clfs,
                ) = self._build_univariate_ensemble(X_concat, y)

            elif self.variant in [4, 5, 6, 7, 8, 9]:  # Ensemble
                (
                    self.sfa_transforms,
                    self.sfa_clfs,
                    self.sax_transforms,
                    self.sax_clfs,
                ) = self._build_dimension_ensemble(X, y)

        self.oob_score_ = self.get_ensemble_oob_score()

    def _preprocess_data_for_transform(self, X):
        """Preprocess data for transformation in the same way as during training.
        
        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            
        Returns
        -------
        X_processed : np.ndarray
            Preprocessed data ready for SFA/SAX transformation
        """
        if self._n_channels == 1:  # Univariate
            return np.squeeze(X)
        else:  # Multivariate
            if self.variant in [1, 2, 3]:  # Concatenate
                return X.reshape(*X.shape[:-2], -1)
            elif self.variant in [4, 5, 6, 7, 8, 9]:  # Ensemble - return as is for dimension-wise processing
                return X

    def _build_univariate_ensemble(self, X, y):
        """Build RED CoMETS ensemble from the univariate training set (X, y).

        Parameters
        ----------
        X : np.ndarray
            2D np.ndarray of shape (n_cases, n_timepoints)
            The training data.
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            The class labels.

        Returns
        -------
        sfa_transforms :
            List of ``SFA()`` instances with random word length and alpabet size
        sfa_clfs :
            List of ``(RandomForest(), weight)`` tuples fitted on `SFA`
            transformed training data
        sax_transforms :
            List of ``SAX()`` instances with random word length and alpabet size
        sax_clfs :
            List of ``(RandomForest(), weight)`` tuples fitted on `SAX`
            transformed training data
        """
        _check_soft_dependencies(
            "imbalanced-learn",
            package_import_alias={"imbalanced-learn": "imblearn"},
            severity="error",
            obj=self,
        )

        from imblearn.over_sampling import SMOTE, RandomOverSampler

        # Store the fitted normalizer for later use in prediction
        self._normalizer = Normalizer()
        X = self._normalizer.fit_transform(X).squeeze()

        if self.variant in [1, 2, 3]:
            perc_length = self.perc_length / self._n_channels
        else:
            perc_length = self.perc_length

        n_lenses = max(2 * int(perc_length * X.shape[1] // 100), 2)

        # For regression tasks, skip oversampling since it's not applicable
        if self.use_regression:
            X_smote = X
            y_smote = y
        else:
            # Classification oversampling logic
            min_neighbours = min(Counter(y).items(), key=lambda k: k[1])[1] #These are determined by how many times each class label appears
            max_neighbours = max(Counter(y).items(), key=lambda k: k[1])[1]

            if self.debug_mode:
                print(f"min_neighbours: {min_neighbours}")
                print(f"max_neighbours: {max_neighbours}")
                print("\n")

            if min_neighbours == max_neighbours: #NOTE: SMOTE could add extra data depending on if we need too because of the min_neighbors requirement.
                X_smote = X
                y_smote = y

            else:
                if min_neighbours > 5:
                    min_neighbours = 6
                try:
                    X_smote, y_smote = SMOTE(
                        sampling_strategy="all",
                        k_neighbors=NearestNeighbors(
                            n_neighbors=min_neighbours - 1, n_jobs=self.n_jobs
                        ),
                        random_state=self.random_state,
                    ).fit_resample(X, y)

                except ValueError:
                    X_smote, y_smote = RandomOverSampler(
                        sampling_strategy="all",
                        random_state=self.random_state
                    ).fit_resample(X, y)
                
        if self.debug_mode:
            print(f"X_smote shape: {X_smote.shape}")
            print(f"y_smote shape: {y_smote.shape}")
            print("\n")

        lenses = self._get_random_lenses(X_smote, n_lenses)
        sfa_lenses = lenses[: n_lenses // 2]
        sax_lenses = lenses[n_lenses // 2 :]

        # For regression, use a fixed CV value; for classification, use class-based CV
        if self.use_regression:
            cv = min(5, len(y_smote) // 10)  # Use 5-fold CV or smaller based on sample size
        else:
            cv = np.min([5, len(y_smote) // len(list(set(y_smote)))])

        sfa_transforms = [
            SFA(
                word_length=w,
                alphabet_size=a,
                window_size=X_smote.shape[1], #NOTE: SMOTE could add extra data
                binning_method="equi-width",
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            for w, a in sfa_lenses
        ]

        sfa_clfs = []
        for sfa in sfa_transforms:
            sfa_dics = sfa.fit_transform(X_smote, y_smote) #NOTE: SMOTE could add extra data
            X_sfa = np.array([sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]])

            if self.debug_mode:
                print(f"X_sfa shape: {X_sfa.shape}")

            if self.static is not None:
                X_sfa = np.hstack([X_sfa, self._prepare_static(X_sfa)])

            if self.use_regression:
                rf = RandomForestRegressor(
                    n_estimators=self.n_trees,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            else:
                rf = RandomForestClassifier(
                    n_estimators=self.n_trees,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    class_weight=self.class_weight
                )
            rf.fit(X_sfa, y_smote)

            if self.variant == 1:
                weight = 1
            elif self.variant == 3:
                scoring = 'r2' if self.use_regression else 'accuracy'
                weight = cross_val_score(
                    rf, X_sfa, y_smote, cv=cv, n_jobs=self.n_jobs, scoring=scoring
                ).mean()

            else:
                weight = None

            sfa_clfs.append((rf, weight))

        sax_transforms = [
            SAX(n_segments=w, alphabet_size=a, znormalized=True) for w, a in sax_lenses
        ]

        sax_clfs = []
        for X_sax in self._parallel_sax(sax_transforms, X_smote):
            if self.static is not None:
                X_sax = np.hstack([X_sax, self._prepare_static(X_sax)])

            if self.use_regression:
                rf = RandomForestRegressor(
                    n_estimators=self.n_trees,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    oob_score=True,
                    bootstrap=True
                )
            else:
                rf = RandomForestClassifier(
                    n_estimators=self.n_trees,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    oob_score=True,
                    bootstrap=True,# Ensure OOB score is enabled
                    class_weight=self.class_weight
                )
            rf.fit(X_sax, y_smote)

            if self.variant == 1:
                weight = 1
            elif self.variant == 3:
                scoring = 'r2' if self.use_regression else 'accuracy'
                weight = cross_val_score(
                    rf, X_sax, y_smote, cv=cv, n_jobs=self.n_jobs, scoring=scoring
                ).mean()
            else:
                weight = None

            sax_clfs.append((rf, weight))

        return sfa_transforms, sfa_clfs, sax_transforms, sax_clfs

    def _build_dimension_ensemble(self, X, y):
        """Build an ensemble of univariate RED CoMETS ensembles over dimensions.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The training data.
            ``n_channels > 1``
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            The class labels.

        Returns
        -------
        sfa_transforms : list
            List of lists of ``SFA()`` instances with random word length and alpabet
            size
        sfa_clfs : list
            List of lists of ``(RandomForest(), weight)`` tuples fitted on
            `SFA` transformed training data
        sax_transforms : list
            List of lists of ``SAX()`` instances with random word length and alpabet
            size
        sax_clfs : list
            List of lists ``(RandomForest(), weight)`` tuples fitted on `SAX`
            transformed training data
        """
        sfa_transforms = []
        sfa_clfs = []
        sax_transforms = []
        sax_clfs = []

        for d in range(self._n_channels):
            X_d = X[:, d, :]

            (
                sfa_trans_d,
                sfa_clfs_d,
                sax_trans_d,
                sax_clfs_d,
            ) = self._build_univariate_ensemble(X_d, y)

            sfa_transforms.append(sfa_trans_d)
            sfa_clfs.append(sfa_clfs_d)

            sax_transforms.append(sax_trans_d)
            sax_clfs.append(sax_clfs_d)

        return sfa_transforms, sfa_clfs, sax_transforms, sax_clfs

    def _predict(self, X) -> np.ndarray:
        """Predicts labels/values for sequences in X.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predictions for.

        Returns
        -------
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            Predicted class labels or regression values.
        """
        if self.use_regression:
            return self._predict_regression(X)
        else:
            return np.array(
                [self.classes_[i] for i in self._predict_proba(X).argmax(axis=1)]
            )

    def _predict_regression(self, X) -> np.ndarray:
        """Predicts regression values for sequences in X.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predictions for.

        Returns
        -------
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            Predicted regression values.
        """
        if X.shape[1] == 1:  # Univariate
            return self._predict_regression_univariate(np.squeeze(X))
        else:  # Multivariate
            if self.variant in [1, 2, 3]:  # Concatenate
                X_concat = X.reshape(*X.shape[:-2], -1)  # Concatenate channels
                return self._predict_regression_univariate(X_concat)
            elif self.variant in [4, 5, 6, 7, 8, 9]:
                return self._predict_regression_dimension_ensemble(X)  # Ensemble

    def _predict_proba(self, X) -> np.ndarray:
        """Predicts labels probabilities for sequences in X.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predict probabilities for.

        Returns
        -------
        y : np.ndarray
            2D np.ndarray of shape (n_cases, n_classes_)
            Predicted probabilities using the ordering in ``classes_``.
        """
        if X.shape[1] == 1:  # Univariate
            return self._predict_proba_unvivariate(np.squeeze(X))
        else:  # Multivariate
            if self.variant in [1, 2, 3]:  # Concatenate
                if self.debug_mode:
                    print(f"X shape before reshaping: {X.shape}")
                    print("\n")

                    if self.static is not None:
                        print(f"Static shape: {self.static.shape}")
                        print("\n")
                X_concat = X.reshape(*X.shape[:-2], -1)  # Concatenate channels
                return self._predict_proba_unvivariate(X_concat)
            elif self.variant in [4, 5, 6, 7, 8, 9]:
                return self._predict_proba_dimension_ensemble(X)  # Ensemble

    def _predict_proba_unvivariate(self, X) -> np.ndarray:
        """Predicts labels probabilities for sequences in univariate X.

        Parameters
        ----------
        X : np.ndarray
            2D np.ndarray of shape (n_cases, n_timepoints)
            The data to make predict probabilities for.

        Returns
        -------
        y : np.ndarray
            2D np.ndarray of shape (n_cases, n_classes_)
            Predicted probabilities using the ordering in ``classes_``.
        """

        if self.debug_mode:
            print(f"X shape: {X.shape}")
            print("\n")

            if self.static is not None:
                print(f"Static shape: {self.static.shape}")
                print("\n")
        
        # Use the fitted normalizer from training
        if hasattr(self, '_normalizer'):
            X = self._normalizer.transform(X).squeeze()
        else:
            # Fallback if normalizer not available
            X = Normalizer().fit_transform(X).squeeze() 

        # Check if n_classes_ is properly set
        if not hasattr(self, 'n_classes_') or self.n_classes_ is None or self.n_classes_ <= 0:
            print(f"REDCOMETS _predict_proba_unvariate() - n_classes_ is invalid: {getattr(self, 'n_classes_', 'not set')}")
            # Try to infer from classes_ if available
            if hasattr(self, 'classes_') and self.classes_ is not None:
                self.n_classes_ = len(self.classes_)
                print(f"REDCOMETS _predict_proba_unvariate() - Inferred n_classes_ from classes_: {self.n_classes_}")
            else:
                raise ValueError("n_classes_ is not properly set and cannot be inferred")

        pred_mat = np.zeros((X.shape[0], self.n_classes_))

        for sfa, (rf, weight) in zip(self.sfa_transforms, self.sfa_clfs):
            sfa_dics = sfa.transform(X)
            X_sfa = np.array([sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]])
            if self.static is not None:
                X_sfa = np.hstack([X_sfa, self._prepare_static(X_sfa)])
            rf_pred_mat = rf.predict_proba(X_sfa)

            if self.variant == 2:
                weight = np.mean(rf_pred_mat.max(axis=1))

            pred_mat += rf_pred_mat * weight

        for X_sax, (rf, weight) in zip(
            self._parallel_sax(self.sax_transforms, X), self.sax_clfs
        ):
            if self.static is not None:
                X_sax = np.hstack([X_sax, self._prepare_static(X_sax)])
            rf_pred_mat = rf.predict_proba(X_sax)

            if self.variant == 2:
                weight = np.mean(rf_pred_mat.max(axis=1))

            pred_mat += rf_pred_mat * weight

        pred_mat /= np.sum(pred_mat, axis=1).reshape(-1, 1)  # Rescales rows to sum to 1
        return pred_mat

    def _predict_proba_dimension_ensemble(self, X) -> np.ndarray:
        """Predicts labels probabilities using ensemble over the dimensions.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predict probabilities for.
            ``n_channels > 1``

        Returns
        -------
        y : np.ndarray
            2D np.ndarray of shape (n_cases, n_classes_)
            Predicted probabilities using the ordering in ``classes_``.
        """
        # Use the fitted normalizer from training
        if hasattr(self, '_normalizer'):
            X = self._normalizer.transform(X)
        else:
            # Fallback if normalizer not available
            X = Normalizer().fit_transform(X)

        ensemble_pred_mats = None

        for d in range(self._n_channels):
            sfa_transforms = self.sfa_transforms[d]
            sfa_clfs = self.sfa_clfs[d]

            sax_transforms = self.sax_transforms[d]
            sax_clfs = self.sax_clfs[d]

            X_d = X[:, d, :]

            if self.variant in [6, 7, 8, 9]:
                dimension_pred_mats = None
            for sfa, (rf, _) in zip(sfa_transforms, sfa_clfs):
                sfa_dics = sfa.transform(X_d)
                X_sfa = np.array(
                    [sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]]
                )

                rf_pred_mat = rf.predict_proba(X_sfa)

                if self.variant in [4, 5]:
                    if ensemble_pred_mats is None:
                        ensemble_pred_mats = [rf_pred_mat]
                    else:
                        ensemble_pred_mats = np.concatenate(
                            (ensemble_pred_mats, [rf_pred_mat])
                        )

                elif self.variant in [6, 7, 8, 9]:
                    if dimension_pred_mats is None:
                        dimension_pred_mats = [rf_pred_mat]
                    else:
                        dimension_pred_mats = np.concatenate(
                            (dimension_pred_mats, [rf_pred_mat])
                        )

            for X_sax, (rf, _) in zip(
                self._parallel_sax(sax_transforms, X_d), sax_clfs
            ):
                rf_pred_mat = rf.predict_proba(X_sax)

                if self.variant in [4, 5]:
                    if ensemble_pred_mats is None:
                        ensemble_pred_mats = [rf_pred_mat]
                    else:
                        ensemble_pred_mats = np.concatenate(
                            (ensemble_pred_mats, [rf_pred_mat])
                        )

                elif self.variant in [6, 7, 8, 9]:
                    if dimension_pred_mats is None:
                        dimension_pred_mats = [rf_pred_mat]
                    else:
                        dimension_pred_mats = np.concatenate(
                            (dimension_pred_mats, [rf_pred_mat])
                        )

            if self.variant in [6, 7, 8, 9]:
                if self.variant in [6, 7]:
                    fused_dimension_pred_mat = np.sum(dimension_pred_mats, axis=0)
                elif self.variant in [8, 9]:
                    weights = np.array(
                        [np.mean(mat.max(axis=1)) for mat in dimension_pred_mats]
                    ).reshape(-1, 1)
                    fused_dimension_pred_mat = np.sum(
                        dimension_pred_mats * weights[:, np.newaxis], axis=0
                    )

                if ensemble_pred_mats is None:
                    ensemble_pred_mats = [fused_dimension_pred_mat]
                else:
                    ensemble_pred_mats = np.concatenate(
                        (ensemble_pred_mats, [fused_dimension_pred_mat])
                    )

        if self.variant in [4, 6, 7]:
            pred_mat = np.sum(np.array(ensemble_pred_mats), axis=0)
        elif self.variant in [5, 8, 9]:
            weights = np.array(
                [np.mean(mat.max(axis=1)) for mat in ensemble_pred_mats]
            ).reshape(-1, 1)
            pred_mat = np.sum(ensemble_pred_mats * weights[:, np.newaxis], axis=0)
        pred_mat /= np.sum(pred_mat, axis=1).reshape(-1, 1)  # Rescales rows to sum to 1
        return pred_mat

    def _predict_regression_univariate(self, X) -> np.ndarray:
        """Predicts regression values for sequences in univariate X.

        Parameters
        ----------
        X : np.ndarray
            2D np.ndarray of shape (n_cases, n_timepoints)
            The data to make predictions for.

        Returns
        -------
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            Predicted regression values.
        """
        # For regression, we don't need to normalize the input data
        # The SFA and SAX transforms handle the data appropriately
        X = X.squeeze()

        predictions = []
        weights = []

        for sfa, (rf, weight) in zip(self.sfa_transforms, self.sfa_clfs):
            sfa_dics = sfa.transform(X)
            X_sfa = np.array([sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]])
            if self.static is not None:
                X_sfa = np.hstack([X_sfa, self._prepare_static(X_sfa)])
            rf_pred = rf.predict(X_sfa)
            predictions.append(rf_pred)
            weights.append(weight if weight is not None else 1)

        for X_sax, (rf, weight) in zip(
            self._parallel_sax(self.sax_transforms, X), self.sax_clfs
        ):
            if self.static is not None:
                X_sax = np.hstack([X_sax, self._prepare_static(X_sax)])
            rf_pred = rf.predict(X_sax)
            predictions.append(rf_pred)
            weights.append(weight if weight is not None else 1)

        # Weighted average of predictions
        total_weight = sum(weights)
        final_pred = sum(pred * w for pred, w in zip(predictions, weights)) / total_weight
        return final_pred

    def _predict_regression_dimension_ensemble(self, X) -> np.ndarray:
        """Predicts regression values using ensemble over the dimensions.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The data to make predictions for.
            ``n_channels > 1``

        Returns
        -------
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            Predicted regression values.
        """
        # For regression, we don't need to normalize the input data
        # The SFA and SAX transforms handle the data appropriately

        ensemble_predictions = []
        ensemble_weights = []

        for d in range(self._n_channels):
            sfa_transforms = self.sfa_transforms[d]
            sfa_clfs = self.sfa_clfs[d]

            sax_transforms = self.sax_transforms[d]
            sax_clfs = self.sax_clfs[d]

            X_d = X[:, d, :]

            if self.variant in [6, 7, 8, 9]:
                dimension_predictions = []
                dimension_weights = []

            for sfa, (rf, weight) in zip(sfa_transforms, sfa_clfs):
                sfa_dics = sfa.transform(X_d)
                X_sfa = np.array(
                    [sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]]
                )
                rf_pred = rf.predict(X_sfa)

                if self.variant in [4, 5]:
                    ensemble_predictions.append(rf_pred)
                    ensemble_weights.append(weight if weight is not None else 1)
                elif self.variant in [6, 7, 8, 9]:
                    dimension_predictions.append(rf_pred)
                    dimension_weights.append(weight if weight is not None else 1)

            for X_sax, (rf, weight) in zip(
                self._parallel_sax(sax_transforms, X_d), sax_clfs
            ):
                rf_pred = rf.predict(X_sax)

                if self.variant in [4, 5]:
                    ensemble_predictions.append(rf_pred)
                    ensemble_weights.append(weight if weight is not None else 1)
                elif self.variant in [6, 7, 8, 9]:
                    dimension_predictions.append(rf_pred)
                    dimension_weights.append(weight if weight is not None else 1)

            if self.variant in [6, 7, 8, 9]:
                if self.variant in [6, 7]:
                    # Simple average for dimension
                    fused_pred = np.mean(dimension_predictions, axis=0)
                elif self.variant in [8, 9]:
                    # Weighted average for dimension
                    total_weight = sum(dimension_weights)
                    fused_pred = sum(pred * w for pred, w in zip(dimension_predictions, dimension_weights)) / total_weight

                ensemble_predictions.append(fused_pred)
                ensemble_weights.append(1.0)  # Equal weight for each dimension

        if self.variant in [4, 6, 7]:
            # Simple average across ensemble
            final_pred = np.mean(ensemble_predictions, axis=0)
        elif self.variant in [5, 8, 9]:
            # Weighted average across ensemble
            total_weight = sum(ensemble_weights)
            final_pred = sum(pred * w for pred, w in zip(ensemble_predictions, ensemble_weights)) / total_weight
        
        return final_pred

    def _get_random_lenses(self, X, n_lenses):
        """Randomly select <word length, alphabet size> pairs.

        Parameters
        ----------
        X : np.ndarray
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints)
            The training data.
        n_lenses : int
            Number of lenses to select.

        Returns
        -------
        lenses : list of list
            Randomly selected lenses.
        """
        maxCoof = 130
        if X.shape[1] < maxCoof:
            maxCoof = X.shape[1] - 1

        n_segments = range(3, maxCoof)

        maxBin = 26
        alphas = range(3, maxBin)

        rng = check_random_state(self.random_state)
        lenses = np.transpose(
            [rng.choice(n_segments, size=n_lenses), rng.choice(alphas, size=n_lenses)]
        ).tolist()

        return lenses

    def _parallel_sax(self, sax_transforms, X):
        """Apply multiple SAX transforms to X in parallel.

        Parameters
        ----------
        sax_transforms : list
            List of ``SAX()`` instances
        X : np.ndarray
            2D np.ndarray of shape (n_cases, n_timepoints)
            The data to transform.
        """

        def _sax_wrapper(sax):
            return np.squeeze(sax.fit_transform(X))

        sax_parallel_res = Parallel(n_jobs=self.n_jobs, backend=self.parallel_backend)(
            delayed(_sax_wrapper)(sax) for sax in sax_transforms
        )
        return sax_parallel_res

    def _compute_rf_proximities(self, rf, X: np.ndarray) -> np.ndarray:
        """
        Compute the proximity matrix for samples in X using a single fitted RandomForest estimator.
        Each element (i,j) is the fraction of trees in which samples i and j share the same leaf.
        """
        # Store the current estimator temporarily
        original_estimator = getattr(self, '_estimator', None)
        
        # Set the estimator for this computation
        self._estimator = rf
        self.leaf_matrix = rf.apply(X)  # shape: (n_samples, n_trees)
        
        if self.prox_method == 'oob':
            self.oob_indices = self.get_oob_indices(X)
            self.oob_leaves = self.oob_indices * self.leaf_matrix

        if self.prox_method == 'rfgap':
            self.oob_indices = self.get_oob_indices(X)
            self.in_bag_counts = self.get_in_bag_counts(X)
            self.in_bag_indices = 1 - self.oob_indices
            self.in_bag_leaves = self.in_bag_indices * self.leaf_matrix
            self.oob_leaves = self.oob_indices * self.leaf_matrix

        n, _ = self.leaf_matrix.shape

        prox_vals, rows, cols = self.get_proximity_vector(0)
        for i in range(1, n):
            if self._estimator.verbose and i % 100 == 0:
                print('Finished with {} rows'.format(i))
            prox_val_temp, rows_temp, cols_temp = self.get_proximity_vector(i)
            prox_vals.extend(prox_val_temp)
            rows.extend(rows_temp)
            cols.extend(cols_temp)

        if self.triangular and self.prox_method != 'rfgap':
            prox_sparse = sparse.csr_matrix(
                (
                    np.array(prox_vals + prox_vals),
                    (np.array(rows + cols), np.array(cols + rows))
                ),
                shape=(n, n)
            )
            prox_sparse.setdiag(1)
        else:
            prox_sparse = sparse.csr_matrix(
                (np.array(prox_vals), (np.array(rows), np.array(cols))),
                shape=(n, n)
            )

        if self.force_symmetric:
            prox_sparse = (prox_sparse + prox_sparse.transpose()) / 2

        # Restore the original estimator
        if original_estimator is not None:
            self._estimator = original_estimator
        else:
            delattr(self, '_estimator')

        if self.matrix_type == 'dense':
            return np.array(prox_sparse.todense())
        else:
            return prox_sparse



    def get_ensemble_proximities(self, X: np.ndarray, group: str = "all") -> np.ndarray:
        """
        Compute the aggregated proximity matrix for the ensemble of random forests in the model.
        
        Parameters
        ----------
        X : np.ndarray
            Input data appropriate for the model. The data is first transformed using the 
            corresponding SFA or SAX transform.
        group : str, default="all"
            Which model group to use: "sfa", "sax", or "all" (aggregates both).
        
        Returns
        -------
        np.ndarray
            The aggregated proximity matrix computed as the weighted average of proximities 
            from the ensemble models.
        
        Note
        ----
        The method uses each (rf, weight) pair from self.sfa_clfs and self.sax_clfs along with 
        their corresponding transformations from self.sfa_transforms and self.sax_transforms.
        """
        # Preprocess X the same way as during training
        X_processed = self._preprocess_data_for_transform(X)
        
        proximities_list = []
        weights_list = []

        if group in ("sfa", "all"):
            for (rf, weight), sfa in zip(self.sfa_clfs, self.sfa_transforms):
                # Transform X using the SFA transform
                sfa_dics = sfa.transform(X_processed) # Use transform, not fit_transform for test data
                X_trans = np.array([sfa.word_list(list(d.keys())[0]) for d in sfa_dics[0]])
                if self.static is not None:
                    X_trans = np.hstack([X_trans, self._prepare_static(X_trans)])
                prox = self._compute_rf_proximities(rf, X_trans)
                proximities_list.append(prox)
                weights_list.append(weight if weight is not None else 1)

        if group in ("sax", "all"):
            for (rf, weight), sax in zip(self.sax_clfs, self.sax_transforms):
                # Transform X using the SAX transform
                X_trans = sax.transform(X_processed)  # Use transform, not fit_transform for test data
                X_trans = np.squeeze(X_trans)
                if self.static is not None:
                    X_trans = np.hstack([X_trans, self._prepare_static(X_trans)])
                prox = self._compute_rf_proximities(rf, X_trans)
                proximities_list.append(prox)
                weights_list.append(weight if weight is not None else 1)

        if not proximities_list:
            raise ValueError("No models available for group: " + group)

        # Weighted average of proximities
        total_weight = sum(weights_list)
        aggregated = sum(prox * w for prox, w in zip(proximities_list, weights_list)) / total_weight
        return aggregated
    
    def get_ensemble_oob_score(self, group: str = "all") -> float:
        """
        Compute the aggregated out-of-bag (OOB) score for the ensemble of random forests.

        Parameters
        ----------
        group : str, default="all"
            Which model group to use: "sfa", "sax", or "all" (aggregates both).

        Returns
        -------
        float
            The aggregated OOB score computed as the weighted average of OOB scores
            from the ensemble models.

        Note
        ----
        This method assumes that the individual random forests have been trained with
        `oob_score=True`.
        """
        oob_scores = []
        weights = []

        if group in ("sfa", "all"):
            for (rf, weight) in self.sfa_clfs:
                if hasattr(rf, "oob_score_"):
                    oob_scores.append(rf.oob_score_)
                    weights.append(weight if weight is not None else 1)

        if group in ("sax", "all"):
            for (rf, weight) in self.sax_clfs:
                if hasattr(rf, "oob_score_"):
                    oob_scores.append(rf.oob_score_)
                    weights.append(weight if weight is not None else 1)

        if not oob_scores:
            raise ValueError("No OOB scores available for group: " + group)

        # Weighted average of OOB scores
        total_weight = sum(weights)
        aggregated_oob_score = sum(score * w for score, w in zip(oob_scores, weights)) / total_weight
        return aggregated_oob_score

    def get_proximities(self):
        """Get proximity matrix for the training data.
        
        Returns
        -------
        np.ndarray
            Proximity matrix for the training data.
        """
        return self.get_ensemble_proximities(self.trained_data)
    
    def prox_extend(self, X):
        """Get proximity matrix for new data.
        
        Parameters
        ----------
        X : np.ndarray or pd.DataFrame
            Input data to compute proximities for.
            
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
        
        # For REDCOMETS, we need to compute proximities between test data and training data
        # This is a simplified implementation that creates a proximity matrix
        # based on the ensemble predictions
        
        n_test = X.shape[0]
        n_train = self.trained_data.shape[0]
        
        # Create a proximity matrix of shape (n_test, n_train)
        # For now, we'll use a simple approach based on the ensemble predictions
        # This is not ideal but will work for the imputation context
        
        # Get predictions for test data
        if self.use_regression:
            test_pred = self._predict_regression(X)
            train_pred = self._predict_regression(self.trained_data)
            
            # For regression, compute similarity based on predicted values
            # Normalize predictions to [0,1] range for similarity computation
            test_pred_norm = (test_pred - test_pred.min()) / (test_pred.max() - test_pred.min() + 1e-8)
            train_pred_norm = (train_pred - train_pred.min()) / (train_pred.max() - train_pred.min() + 1e-8)
            
            # Compute similarity based on normalized predictions
            # This creates a proximity matrix where similar predictions have higher proximity
            proximity_matrix = np.outer(test_pred_norm, train_pred_norm)
        else:
            test_proba = self._predict_proba(X)
            train_proba = self._predict_proba(self.trained_data)
            
            # Compute similarity based on prediction probabilities
            # This creates a proximity matrix where similar predictions have higher proximity
            proximity_matrix = np.dot(test_proba, train_proba.T)
        
        # Normalize the proximity matrix
        row_sums = proximity_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        proximity_matrix = proximity_matrix / row_sums
        
        return proximity_matrix
    
    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        dict
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        return {
            "variant": 3,
            "n_trees": 3,
        }
    
    def predict(self, X, static=None):
        """Predict class labels for samples in X, optionally using static features.

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints) or 2D DataFrame.
        static : array-like, default=None
            Static features to use for prediction.

        Returns
        -------
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            Predicted class labels.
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
            
        if static is not None:
            old_static = self.static
            self.static = static
            y_pred = self._predict(X)
            self.static = old_static
            return y_pred
        else:
            return self._predict(X)
    
    def score(self, X, y):
        """Score the model on test data.

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame
            3D np.ndarray of shape (n_cases, n_channels, n_timepoints) or 2D DataFrame.
        y : np.ndarray
            1D np.ndarray of shape (n_cases)
            True labels/values.

        Returns
        -------
        float
            Accuracy score for classification or R² score for regression.
        """
        try:
            # Handle 2D DataFrame input (from RF-GAP imputation)
            if hasattr(X, 'shape') and len(X.shape) == 2:
                # Convert DataFrame to 3D format: (n_cases, 1, n_features)
                if hasattr(X, 'values'):
                    # It's a pandas DataFrame
                    X_3d = np.expand_dims(X.values, axis=1)
                else:
                    # It's a numpy array
                    X_3d = np.expand_dims(X, axis=1)
            elif X.ndim == 2:
                X_3d = np.expand_dims(X, axis=1)
            elif X.ndim == 3:
                X_3d = X
            else:
                raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")
            
            # Make predictions
            y_pred = self._predict(X_3d)
            
            # Calculate appropriate score
            if self.use_regression:
                return r2_score(y, y_pred)
            else:
                return np.mean(y_pred == y)
            
        except Exception as e:
            # Return a default score if prediction fails
            return np.nan

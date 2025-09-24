from aeon.transformations.collection.convolution_based import MultiRocket, MiniRocket
from rfgap import RFGAP
import numpy as np

#Build the RFGAP Rocket Class
class RFGAP_Rocket():
    """RFGAP Rocket Class. 
    Time series classification using RFGAP and Rocket.
    """

    def __init__(self, prediction_type = "classification", prox_method = "rfgap", rocket = "Multi", use_regression = False, **kwargs):
        """Initialize the RFGAP Rocket Class.

        Parameters
        ----------
        classification : bool, optional
            If True, use classification. If False, use regression. The default is True.

        rocket : str, optional
            The type of Rocket to use. The default is "Multi".
            Options are "Multi" or "Mini".

        kwargs : dict, optional
            Additional arguments to pass to the Rocket classes.
            The default is {}.
        """
        # Remove class_weight from kwargs if it exists
        if "class_weight" in kwargs:
            del kwargs["class_weight"]
            print(f"Removed class_weight from kwargs: {kwargs}")
            print(f"Class weights are used by default")
            
        if rocket.lower() == "multi":
            self.rocket = MultiRocket(**kwargs)
        elif rocket.lower() == "mini":
            self.rocket = MiniRocket(**kwargs)
        else:
            raise ValueError("rocket must be 'Multi' or 'Mini'")

        #Initialize rfgap
        if use_regression:

            self.rf_gap = RFGAP(prediction_type = "regression",
                                prox_method = prox_method,
                                matrix_type='dense',
                                oob_score = True,
                                )
        else:
            self.rf_gap = RFGAP(prediction_type = "classification",
                                prox_method = prox_method,
                                matrix_type='dense',
                                oob_score = True,
                                class_weight='balanced')
        
        # Initialize oob_score_ for compatibility with RF-GAP imputation
        self.oob_score_ = None

        
    def fit(self, X, y, static=None, weights=None):
        """Fit the RFGAP Rocket Class.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_timestamps, n_features) or (n_samples, n_features)
            The input time series data or 2D DataFrame.
        y : array-like, shape (n_samples,)
            The target labels.
        static : array-like, shape (n_samples, n_static_features), optional
            The static features. The default is None.
        weights : float, optional
            The percentage weight to assign to static variables. Should be between 0 and 1.
            If None, no weighting is applied. The default is None.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_samples, 1, n_features)
            X = np.expand_dims(X.values, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")
            
        # Transform the time series data using Rocket
        self.rocket.fit(X)
        X_transformed = self.rocket.transform(X)

        # Append Static features to the transformed data
        if static is not None:
            if weights is not None:
                # Calculate the duplication factor to balance the feature proportions
                time_series_size = X_transformed.shape[1]
                static_size = static.shape[1]
                duplication_factor = int((weights * time_series_size) / static_size)
                static = np.tile(static, (1, duplication_factor))
            X_transformed = np.concatenate((X_transformed, static), axis=1)

        # Fit the RFGAP model
        self.rf_gap.fit(X_transformed, y)
        
        # Set oob_score_ for compatibility with RF-GAP imputation
        if hasattr(self.rf_gap, 'oob_score_'):
            self.oob_score_ = self.rf_gap.oob_score_
        else:
            self.oob_score_ = 0.0

    def get_proximities(self):
        """Get proximity matrix for the training data.
        
        Returns
        -------
        np.ndarray or csr_matrix
            Proximity matrix for the training data.
        """
        proximities = self.rf_gap.get_proximities()
        
        # Ensure the result is 2D and handle potential issues
        if hasattr(proximities, 'shape'):
            if len(proximities.shape) == 1:
                # If we get a 1D array, something is wrong with the RFGAP model
                # This shouldn't happen, but let's handle it gracefully
                raise ValueError(f"RFGAP model returned 1D proximity array with shape {proximities.shape}. Expected 2D matrix.")
            elif len(proximities.shape) != 2:
                raise ValueError(f"RFGAP model returned proximity array with unexpected shape {proximities.shape}. Expected 2D matrix.")
        
        return proximities
    
    def prox_extend(self, X, static=None):
        """Get proximities for new data.
        
        Parameters
        ----------
        X : np.ndarray or pd.DataFrame
            Input data to compute proximities for.
        static : np.ndarray, optional
            Static features for the input data.
            
        Returns
        -------
        np.ndarray or csr_matrix
            Proximity matrix for the input data.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_samples, 1, n_features)
            X = np.expand_dims(X.values, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")
            
        # Transform the time series data using Rocket
        X_transformed = self.rocket.transform(X)

        # Append Static features to the transformed data
        if static is not None:
            X_transformed = np.concatenate((X_transformed, static), axis=1)

        # Get the proximities for the test data
        return self.rf_gap.prox_extend(X_transformed)
    
    def get_test_proximities(self, x_test: np.ndarray, static: np.ndarray = None):
        """Get the proximities for the test data.

        Parameters
        ----------
        x_test : np.ndarray or pd.DataFrame
            The test data.
        static : np.ndarray, optional
            The static features for samples in x_test.

        Returns
        -------
        np.ndarray
            The proximities for the test data.
        """
        return self.prox_extend(x_test, static)
    
    def predict(self, X, static = None):
        """Predict using the RFGAP Rocket Class.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_timestamps, n_features) or (n_samples, n_features)
            The input time series data or 2D DataFrame.
        static : array-like, shape (n_samples, n_static_features), optional
            The static features. The default is None.
        Returns
        -------
        array-like, shape (n_samples,)
            The predicted labels.
        """
        # Handle 2D DataFrame input (from RF-GAP imputation)
        if hasattr(X, 'shape') and len(X.shape) == 2:
            # Convert DataFrame to 3D format: (n_samples, 1, n_features)
            X = np.expand_dims(X.values, axis=1)
        elif X.ndim == 2:
            X = np.expand_dims(X, axis=1)
        elif X.ndim != 3:
            raise ValueError(f"X must be 2D or 3D, but got {X.ndim} dimensions.")
            
        #Transform the time series data using Rocket
        X_transformed = self.rocket.transform(X)

        #Append Static features to the transformed data
        if static is not None:
            X_transformed = np.concatenate((X_transformed, static), axis=1)

        #Predict using the RFGAP model
        return self.rf_gap.predict(X_transformed)

    def score(self, X, y):
        """Score the model on test data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_timestamps, n_features) or (n_samples, n_features)
            The input time series data or 2D DataFrame.
        y : array-like, shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Accuracy score.
        """
        try:
            # Handle 2D DataFrame input (from RF-GAP imputation)
            if hasattr(X, 'shape') and len(X.shape) == 2:
                # Convert DataFrame to 3D format: (n_samples, 1, n_features)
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
            y_pred = self.predict(X_3d)
            
            # Calculate accuracy
            return np.mean(y_pred == y)
            
        except Exception as e:
            # Return a default score if prediction fails
            return np.nan

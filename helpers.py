import numpy as np
import pandas as pd
from scipy import sparse

import matplotlib.pyplot as plt
from sklearn.utils.validation import check_is_fitted
from distutils.version import LooseVersion
import sklearn
if LooseVersion(sklearn.__version__) >= LooseVersion("0.24"):
    # In sklearn version 0.24, forest module changed to be private.
    from sklearn.ensemble._forest import _generate_unsampled_indices
    from sklearn.ensemble import _forest as forest
    from sklearn.ensemble._forest import _generate_sample_indices
else:
    # Before sklearn version 0.24, forest was public, supporting this.
    from sklearn.ensemble.forest import _generate_unsampled_indices # Remove underscore from _forest
    from sklearn.ensemble.forest import _generate_sample_indices # Remove underscore from _forest
    from sklearn.ensemble import forest

def read_tsv(file_path):
    """
    Read a TSV file from the UCR Archive 2018 dataset.
    
    This function reads time series data from a tab-separated values file,
    where the first column contains class labels and the remaining columns
    contain the time series features.
    
    Parameters
    ----------
    file_path : str
        Path to the TSV file. If the path doesn't contain "UCRArchive_2018",
        it will be prepended with the default UCR Archive directory.
    
    Returns
    -------
    tuple
        A tuple containing:
        - data : pd.DataFrame
            The time series data (features only, excluding labels)
        - labels : pd.Series
            The class labels from the first column
    """
    # If the file path doesn't contain the UCR Archive directory, prepend it
    if "UCRArchive_2018" not in file_path:
        file_path = "/yunity/arusty/Time-Series-Imputation/Data/UCRArchive_2018/" + file_path
    
    # Read the TSV file using pandas
    data = pd.read_csv(file_path, sep='\t', header = None)
    
    # Extract labels from the first column
    labels = data.iloc[:, 0]
    
    # Extract features from all columns except the first (labels column)
    data = data.iloc[:, 1:]
    
    return data, labels

# Here is a function to compute within-class outliers.
def getOutlierScores(proxArray, ytrain):
    # the proxArray should be symmetrized first.
    uniqueLabels = np.unique(ytrain)
    mydict = {label:[] for label in uniqueLabels}
    # find out which indices have which class labels:
    for i in range(ytrain.shape[0]):
        label = ytrain[i]
        mydict[label].extend([i])
    # now find the outlier score for each datapoint
    scores = []
    for i in range(ytrain.shape[0]):
        label = ytrain[i]
        PiList = [proxArray[i][k]**2 for k in mydict[label]]
        Pn = np.sum(PiList)
        if Pn == 0:
            print("Warning: index " + str(i) + " has within-class proximity of 0. Changing to 1e-6.")
            Pn = 1e-6
        scores.extend([ytrain.shape[0]/Pn])
    # now we have the raw outlier scores.
    # now let's normalize them.
    medians = {label:0 for label in uniqueLabels}
    mads = {label:0 for label in uniqueLabels}
    for uniquelabel in uniqueLabels:
        proxes = [scores[i] for i in mydict[uniquelabel]]
        medians[uniquelabel] = np.median(proxes)
        #mean = np.mean(proxes)
        tosum = [np.abs(x-medians[uniquelabel]) for x in proxes] #[np.abs(x-mean) for x in proxes]
        mads[uniquelabel] = sum(tosum)/len(tosum)
        
    Scores = [np.abs(scores[i]-medians[ytrain[i]])/mads[ytrain[i]] for i in range(len(scores))]
    
    #raw scores are scores.
    return Scores

class ProximityMixin:
    def prox_extend(self, data):
            """Method to compute proximities between the original training 
            observations and a set of new observations.

            Parameters
            ----------
            data : (n_samples, n_features) array_like (numeric)
            
            Returns
            -------
            array-like
                (if self.matrix_type == `dense`) matrix of pair-wise proximities between
                the training data and the new observations

            csr_matrix
                (if self.matrix_type == `sparse`) a sparse crs_matrix of pair-wise proximities
                between the training data and the new observations
            """
            check_is_fitted(self)
            n, num_trees = self.leaf_matrix.shape
            extended_leaf_matrix = self.apply(data)
            n_ext, _ = extended_leaf_matrix.shape

            prox_vals = []
            rows = []
            cols = []

            if self.prox_method == 'oob':

                for ind in range(n):

                    ind_oob_leaves = np.nonzero(self.oob_leaves[ind, :])[0]

                    tree_counts = np.sum(self.oob_indices[ind, ind_oob_leaves] == np.ones_like(extended_leaf_matrix[:, ind_oob_leaves]), axis = 1)
                    tree_counts[tree_counts == 0] = 1

                    prox_counts = np.sum(self.oob_leaves[ind, ind_oob_leaves]  == extended_leaf_matrix[:, ind_oob_leaves], axis = 1)
                    prox_vec = np.divide(prox_counts, tree_counts)

                    cols_temp = np.nonzero(prox_vec)[0]
                    rows_temp = np.ones(len(cols_temp), dtype = int) * ind
                    prox_temp = prox_vec[cols_temp] 


                    cols.extend(cols_temp)
                    rows.extend(rows_temp)
                    prox_vals.extend(prox_temp)



            elif self.prox_method == 'original':

                for ind in range(n):

                    tree_inds = self.leaf_matrix[ind, :]
                    prox_vec  = np.sum(tree_inds == extended_leaf_matrix, axis = 1)

                    cols_temp = np.nonzero(prox_vec)[0]
                    rows_temp = np.ones(len(cols_temp), dtype = int) * ind
                    prox_temp = prox_vec[cols_temp] / num_trees

                    cols.extend(cols_temp)
                    rows.extend(rows_temp)
                    prox_vals.extend(prox_temp)

            elif self.prox_method == 'rfgap':
  
                for ind in range(n_ext):

                    oob_terminals = extended_leaf_matrix[ind, :] 

                    matches = oob_terminals == self.in_bag_leaves
                    matched_counts = np.where(matches, self.in_bag_counts, 0)

                    ks = np.sum(matched_counts, axis = 0)
                    ks[ks == 0] = 1

                    prox_vec = np.sum(np.divide(matched_counts, ks), axis = 1) / num_trees

                    cols_temp = np.nonzero(prox_vec)[0]
                    rows_temp = np.ones(len(cols_temp), dtype = int) * ind
                    prox_temp = prox_vec[cols_temp]

                    cols.extend(rows_temp)
                    rows.extend(cols_temp)
                    prox_vals.extend(prox_temp)


            prox_sparse = sparse.csr_matrix((np.array(prox_vals), (np.array(cols), np.array(rows))), shape = (n_ext, n))

            if self.matrix_type == 'dense':
                return prox_sparse.todense() 
            else:
                return prox_sparse
            
    def _get_oob_samples(self, data):
        
        """This is a helper function for get_oob_indices. 

        Parameters
        ----------
        data : array_like (numeric) of shape (n_samples, n_features)

        """
        n = len(data)
        oob_samples = []
        for tree in self._estimator.estimators_:
            # Here at each iteration we obtain out-of-bag samples for every tree.
            oob_indices = _generate_unsampled_indices(tree.random_state, n, n)
            oob_samples.append(oob_indices)

        return oob_samples

    def get_oob_indices(self, data):
        
        """This generates a matrix of out-of-bag samples for each decision tree in the forest

        Parameters
        ----------
        data : array_like (numeric) of shape (n_samples, n_features)


        Returns
        -------
        oob_matrix : array_like (n_samples, n_estimators) 

        """
        n = len(data)
        num_trees = self._estimator.n_estimators
        oob_matrix = np.zeros((n, num_trees))
        oob_samples = self._get_oob_samples(data)

        for t in range(num_trees):
            matches = np.unique(oob_samples[t])
            oob_matrix[matches, t] = 1

        return oob_matrix.astype(int)

    def _get_in_bag_samples(self, data):

        """This is a helper function for get_in_bag_indices. 

        Parameters
        ----------
        data : array_like (numeric) of shape (n_samples, n_features)

        """

        n = len(data)
        in_bag_samples = []
        for tree in self._estimator.estimators_:
        # Here at each iteration we obtain in-bag samples for every tree.
            in_bag_sample = _generate_sample_indices(tree.random_state, n, n)
            in_bag_samples.append(in_bag_sample)
        return in_bag_samples

    def get_in_bag_counts(self, data):
        
        """This generates a matrix of in-bag samples for each decision tree in the forest

        Parameters
        ----------
        data : array_like (numeric) of shape (n_samples, n_features)


        Returns
        -------
        in_bag_matrix : array_like (n_samples, n_estimators) 

        """
        n = len(data)
        num_trees = self._estimator.n_estimators
        in_bag_matrix = np.zeros((n, num_trees))
        in_bag_samples = self._get_in_bag_samples(data)

        for t in range(num_trees):
            matches, n_repeats = np.unique(in_bag_samples[t], return_counts = True)
            in_bag_matrix[matches, t] += n_repeats


        return in_bag_matrix
    
    def apply(self, X):
        """Apply the fitted estimator to the data and return the leaf indices.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input data.

        Returns
        -------
        leaf_indices : array-like, shape (n_samples, n_estimators)
            The indices of the leaves for each tree in the forest.
        """
        return self._estimator.apply(X)

    def prox_fit(self, X, x_test = None):
        self.leaf_matrix = self._estimator.apply(X)
            
        if x_test is not None:
            n_test = np.shape(x_test)[0]
            
            self.leaf_matrix_test = self.apply(x_test)
            self.leaf_matrix = np.concatenate((self.leaf_matrix, self.leaf_matrix_test), axis = 0)
                                
        if self.prox_method == 'oob':
            self.oob_indices = self.get_oob_indices(X)
            
            if x_test is not None:
                self.oob_indices = np.concatenate((self.oob_indices, np.ones((n_test, self.n_estimators))))
            
            self.oob_leaves = self.oob_indices * self.leaf_matrix

        if self.prox_method == 'rfgap':

            self.oob_indices = self.get_oob_indices(X)
            self.in_bag_counts = self.get_in_bag_counts(X)

            
            if x_test is not None:
                self.oob_indices = np.concatenate((self.oob_indices, np.ones((n_test, self.n_estimators))))
                self.in_bag_counts = np.concatenate((self.in_bag_counts, np.zeros((n_test, self.n_estimators))))                
                            
            self.in_bag_indices = 1 - self.oob_indices

            self.in_bag_leaves = self.in_bag_indices * self.leaf_matrix
            self.oob_leaves = self.oob_indices * self.leaf_matrix
        
    def get_proximity_vector(self, ind):
        #Implement Checks:
        if self.prox_method not in ['oob', 'original', 'rfgap']:
            raise ValueError("Invalid proximity method. Choose 'oob', 'original', or 'rfgap'.")

        n, num_trees = self.leaf_matrix.shape
        
        prox_vec = np.zeros((1, n))
        if self.prox_method == 'oob':
            if self.triangular:
                ind_oob_leaves = np.nonzero(self.oob_leaves[ind, :])[0]
                tree_counts = np.sum(
                    self.oob_indices[ind, ind_oob_leaves] ==
                    self.oob_indices[ind:, ind_oob_leaves], axis=1
                )
                tree_counts[tree_counts == 0] = 1
                prox_counts = np.sum(
                    self.oob_leaves[ind, ind_oob_leaves] ==
                    self.oob_leaves[ind:, ind_oob_leaves], axis=1
                )
                prox_vec = np.divide(prox_counts, tree_counts)
                cols = np.where(prox_vec != 0)[0] + ind
                rows = np.ones(len(cols), dtype=int) * ind
                data = prox_vec[cols - ind]
            else:
                ind_oob_leaves = np.nonzero(self.oob_leaves[ind, :])[0]
                tree_counts = np.sum(
                    self.oob_indices[ind, ind_oob_leaves] ==
                    self.oob_indices[:, ind_oob_leaves], axis=1
                )
                tree_counts[tree_counts == 0] = 1
                prox_counts = np.sum(
                    self.oob_leaves[ind, ind_oob_leaves] ==
                    self.oob_leaves[:, ind_oob_leaves], axis=1
                )
                prox_vec = np.divide(prox_counts, tree_counts)
                cols = np.nonzero(prox_vec)[0]
                rows = np.ones(len(cols), dtype=int) * ind
                data = prox_vec[cols]

        elif self.prox_method == 'original':
            if self.triangular:
                tree_inds = self.leaf_matrix[ind, :]
                prox_vec = np.sum(tree_inds == self.leaf_matrix[ind:, :], axis=1)
                cols = np.where(prox_vec != 0)[0] + ind
                rows = np.ones(len(cols), dtype=int) * ind
                data = prox_vec[cols - ind] / num_trees
            else:
                tree_inds = self.leaf_matrix[ind, :]
                prox_vec = np.sum(tree_inds == self.leaf_matrix, axis=1)
                cols = np.nonzero(prox_vec)[0]
                rows = np.ones(len(cols), dtype=int) * ind
                data = prox_vec[cols] / num_trees

        elif self.prox_method == 'rfgap':
            oob_trees = np.nonzero(self.oob_indices[ind, :])[0]
            in_bag_trees = np.nonzero(self.in_bag_indices[ind, :])[0]
            terminals = self.leaf_matrix[ind, :]
            matches = terminals == self.in_bag_leaves 
            match_counts = np.where(matches, self.in_bag_counts, 0)
            ks = np.sum(match_counts, axis=0)
            ks[ks == 0] = 1
            ks_in = ks[in_bag_trees]
            ks_out = ks[oob_trees]
            S_out = np.count_nonzero(self.oob_indices[ind, :])
            prox_vec = np.sum(
                np.divide(match_counts[:, oob_trees], ks_out), axis=1
            ) / S_out

            if self.non_zero_diagonal:
                S_in = np.count_nonzero(self.in_bag_indices[ind, :])
                if S_in > 0:
                    prox_vec[ind] = np.sum(
                        np.divide(match_counts[ind, in_bag_trees], ks_in)
                    ) / S_in
                else:
                    prox_vec[ind] = np.sum(
                        np.divide(match_counts[ind, in_bag_trees], ks_in)
                    )
                prox_vec = prox_vec / np.max(prox_vec)
                prox_vec[ind] = 1

            cols = np.nonzero(prox_vec)[0]
            rows = np.ones(len(cols), dtype=int) * ind
            data = prox_vec[cols]

        return data.tolist(), rows.tolist(), cols.tolist()

    def get_proximities(self):
        from scipy import sparse

        check_is_fitted(self)
        n, _ = self.leaf_matrix.shape

        prox_vals, rows, cols = self.get_proximity_vector(0)
        for i in range(1, n):
            
            if hasattr(self._estimator, "verbose"):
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

        if self.matrix_type == 'dense':
            return np.array(prox_sparse.todense())
        else:
            return prox_sparse


def expand_multiindex_to_numpy(df):
    """
    Convert a pandas DataFrame with a MultiIndex (instance, channel) on columns
    and timepoints as rows into a numpy array of shape (n_instances, n_channels, n_timepoints).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with MultiIndex (instance, channel) on columns and timepoints as rows.

    Returns
    -------
    np.ndarray
        Array of shape (n_instances, n_channels, n_timepoints)
    """
    # Ensure the columns are a MultiIndex with two levels
    if not isinstance(df.columns, pd.MultiIndex) or len(df.columns.levels) != 2:
        raise ValueError("Input DataFrame must have a MultiIndex with two levels (instance, channel) on columns.")

    # Get unique instance and channel labels in the order they appear
    instance_labels = df.columns.get_level_values(0).unique()
    channel_labels = df.columns.get_level_values(1).unique()
    n_instances = len(instance_labels)
    n_channels = len(channel_labels)
    n_timepoints = df.shape[0]

    # Create an empty array (n_instances, n_timepoints, n_channels)
    arr = np.empty((n_instances, n_timepoints, n_channels), dtype=df.values.dtype)

    # Fill the array
    for i, inst in enumerate(instance_labels):
        for j, ch in enumerate(channel_labels):
            arr[i, :, j] = df[(inst, ch)].values

    return arr

def flatten_time_series(arr):
    """
    Reshape a 3D array of shape (n_instances, n_channels, n_time_points)
    into a 2D array of shape (n_instances, n_channels * n_time_points).

    Parameters
    ----------
    arr : np.ndarray
        Input array of shape (n_instances, n_channels, n_time_points).

    Returns
    -------
    np.ndarray
        Flattened array of shape (n_instances, n_channels * n_time_points).
    """
    if arr.ndim != 3:
        raise ValueError(f"Input array must be 3D, got shape {arr.shape}")
    n_instances, n_channels, n_time_points = arr.shape
    return arr.reshape(n_instances, n_channels * n_time_points)


def plot_random_time_series(data, indices=None, n=1, labels=None):
    """
    Plot one or more time series from data with all their channels.
    Works with both univariate (2D) and multivariate (3D) time series data.

    Parameters:
    data : np.ndarray or pd.DataFrame
        Time series data. Can be 2D (n_samples, n_timesteps) for univariate 
        or 3D (n_samples, n_channels, n_timesteps) for multivariate.
    indices : list or array of integers, optional
        Indices of the time series to plot. If None, n random time series will be selected.
    n : int, default=1
        Number of random time series to plot when indices is None.
    labels : array-like, optional
        Labels for coloring the time series. If provided, each time series will be colored
        according to its corresponding label value.
    """
    # Convert DataFrame to numpy array if needed
    if hasattr(data, 'values'):
        data = data.values
    
    num_series = data.shape[0]
    # Choose indices
    if indices is None:
        indices = np.random.choice(num_series, size=n, replace=False)
    else:
        indices = np.array(indices)
    
    # Handle different data shapes
    if data.ndim == 2:
        # Univariate data: (n_samples, n_timesteps)
        n_channels = 1
        n_timesteps = data.shape[1]
        is_univariate = True
    elif data.ndim == 3:
        # Multivariate data: (n_samples, n_channels, n_timesteps)
        n_channels = data.shape[1]
        n_timesteps = data.shape[2]
        is_univariate = False
    else:
        raise ValueError(f"Data must be 2D or 3D, got shape {data.shape}")
    
    # Create subplots for each time series for easy comparison
    fig, axs = plt.subplots(1, len(indices), figsize=(6 * len(indices), 4))
    if len(indices) == 1:
        axs = [axs]
    
    # Set up colors if labels are provided
    if labels is not None:
        unique_labels = np.unique(labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        color_map = dict(zip(unique_labels, colors))
        
    for ax, idx in zip(axs, indices):
        if is_univariate:
            # Plot single channel for univariate data
            if labels is not None:
                color = color_map[labels[idx]]
                ax.plot(np.arange(n_timesteps), data[idx, :], label=f'Channel 1 (Label: {labels[idx]})', color=color)
            else:
                ax.plot(np.arange(n_timesteps), data[idx, :], label='Channel 1')
        else:
            # Plot multiple channels for multivariate data
            for ch in range(n_channels):
                if labels is not None:
                    color = color_map[labels[idx]]
                    ax.plot(np.arange(n_timesteps), data[idx, ch, :], 
                           label=f'Channel {ch+1} (Label: {labels[idx]})', color=color)
                else:
                    ax.plot(np.arange(n_timesteps), data[idx, ch, :], label=f'Channel {ch+1}')
        
        ax.set_title(f"Time Series Index {idx}")
        ax.set_xlabel("Time Steps")
        ax.set_ylabel("Value")
        #ax.legend()
    
    plt.tight_layout()
    plt.show()
import numpy as np
from numpy.typing import NDArray

def train_test_split(
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        test_size: float = 0.25,
        random_state: int | None = None,
        shuffle: bool = True) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64]
        ]:
    """"Split feature and target arrays into random train and test subsets.
    
    Args:
        X (NDArray[np.float64]): an array of shape (n_samples, n_features). input feature data
        y (NDArray[np.float64]): an array of shape (n_samples,) or (n_samples, n_outputs). target value corresponding to input 
        test_size (float, optional): the ratio of test subset to the dataset. Defaults to 0.25.
        random_state (int, optional):Controls the randomness of the data shuffling. Defaults to None.
        shuffle (bool, optional): Whether to shuffle data before split. Defaults to True.
    """
    X = np.array(X)
    y = np.array(y)
    n_samples = len(X)
    
    if len(X) != len(y):
        raise ValueError ("The size of X and y must be the same")
    
    if not 0 < test_size < 1:
        raise ValueError ("The test_size must be between 0 and 1")
    
    indices = np.arange(n_samples)
    n_test = int(np.ceil(n_samples * test_size))
    n_train = n_samples - n_test
        
    if n_train == 0:
        raise ValueError ("train set must not be empty")
    
    if shuffle:
        range = np.random.RandomState(random_state)
        range.shuffle(indices)
        
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test

def main() -> None:
    """Run a train/test split demonstration on the weather dataset."""
    import csv

    features = ["Humidity", "Wind Speed (km/h)", "Pressure (millibars)"]
    X, y = [], []
    with open("data/archive/weatherHistory.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            X.append([float(row[column]) for column in features])
            y.append(float(row["Temperature (C)"]))

    X_array = np.asarray(X, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_array, y_array, test_size=0.25, random_state=42
    )
    print(f"Total: {len(X)}")
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")


if __name__ == "__main__":
    main()

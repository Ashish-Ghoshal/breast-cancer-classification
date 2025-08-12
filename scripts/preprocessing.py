import pandas as pd
from sklearn.preprocessing import StandardScaler
# Removed: from imblearn.over_sampling import SMOTE

def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """
    Scales the features of the training and testing datasets using StandardScaler.

    StandardScaler transforms data to have a mean of 0 and a standard deviation of 1.
    This is crucial for distance-based algorithms like KNN and also beneficial for
    many other machine learning algorithms that are sensitive to feature scales.
    The scaler is fitted only on the training data to prevent data leakage.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Testing features.

    Returns:
        tuple: A tuple containing:
            - X_train_scaled (pd.DataFrame): Scaled training features.
            - X_test_scaled (pd.DataFrame): Scaled testing features.
            - scaler_params (dict): Dictionary containing the scaler type, mean, and scale.
    """
    scaler = StandardScaler()

    # Fit the scaler only on the training data.
    X_train_scaled_array = scaler.fit_transform(X_train)
    # Transform both training and testing data using the fitted scaler.
    X_test_scaled_array = scaler.transform(X_test)

    # Convert scaled arrays back to DataFrames, preserving column names.
    X_train_scaled = pd.DataFrame(X_train_scaled_array, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled_array, columns=X_test.columns)

    scaler_params = {
        "scaler_type": "StandardScaler",
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist()
    }

    return X_train_scaled, X_test_scaled, scaler_params

# Removed: apply_smote_if_imbalanced function


if __name__ == '__main__':
    # Example usage with dummy data
    from sklearn.model_selection import train_test_split
    from scripts.data_loader import load_breast_cancer_dataset
    import numpy as np # Added for simulated data

    X, y, _ = load_breast_cancer_dataset()
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_scaled, X_test_scaled, scaler_params = scale_features(X_train, X_test)

    print("Original X_train head:")
    print(X_train.head())
    print("\nScaled X_train head:")
    print(X_train_scaled.head())
    print("\nScaler Parameters:", scaler_params)

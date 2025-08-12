import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_breast_cancer_dataset():
    """
    Loads the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn.

    This dataset is used for binary classification, where features describe
    characteristics of cell nuclei from images, and the target is whether
    the tumor is malignant or benign.

    Returns:
        tuple: A tuple containing:
            - X (pd.DataFrame): Features of the dataset.
            - y (pd.Series): Target variable (0: malignant, 1: benign).
            - target_names (list): List of target class names ('malignant', 'benign').
    """
    cancer = load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target, name="target")
    target_names = list(cancer.target_names)
    return X, y, target_names

if __name__ == '__main__':
    # Example usage:
    features, target, names = load_breast_cancer_dataset()
    print("Breast Cancer Dataset Features Head:")
    print(features.head())
    print("\nBreast Cancer Dataset Target Head:")
    print(target.head())
    print("\nTarget Names:", names)
    print(f"Dataset shape: {features.shape}")
    print(f"Target value counts:\n{target.value_counts()}")

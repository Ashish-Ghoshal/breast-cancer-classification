import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import pandas as pd # Added pandas import for type hinting in functions
from sklearn.decomposition import PCA # For decision boundary visualization
from sklearn.metrics import roc_curve, auc # Import auc for ROC curve
from sklearn.neighbors import KNeighborsClassifier # <--- ADDED THIS IMPORT

def plot_confusion_matrix(cm: np.ndarray, class_names: list, title: str, save_path: str):
    """
    Generates and saves a confusion matrix plot.

    Args:
        cm (np.ndarray): The confusion matrix as a NumPy array.
        class_names (list): A list of class names (labels) for the axes.
        title (str): The title of the plot.
        save_path (str): The full path including filename where the plot will be saved.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar=True, linewidths=.5, linecolor='gray')
    plt.title(title, fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout() # Adjust layout to prevent labels from overlapping
    plt.savefig(save_path)
    plt.close() # Close the plot to free up memory

def plot_class_distribution(y_target: pd.Series, plots_path: str):
    """
    Generates and saves a plot showing the distribution of target classes.

    Args:
        y_target (pd.Series): The target variable.
        plots_path (str): Path to the directory where the plot should be saved.
    """
    plt.figure(figsize=(7, 5))
    # Rename for clarity in plot ticks
    diagnosis_labels = {0: 'Malignant', 1: 'Benign'}
    sns.countplot(x=y_target.map(diagnosis_labels), palette='viridis')
    plt.title('Distribution of Target Classes')
    plt.xlabel('Diagnosis')
    plt.ylabel('Count')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_path, 'class_distribution.png'))
    plt.close()

def plot_feature_distributions(X_features: pd.DataFrame, y_target: pd.Series, features_to_plot: list, plots_path: str, target_names: list):
    """
    Generates and saves histogram and box plots for selected features.

    Args:
        X_features (pd.DataFrame): The feature DataFrame.
        y_target (pd.Series): The target variable.
        features_to_plot (list): List of feature names to plot.
        plots_path (str): Path to the directory where plots should be saved.
        target_names (list): List of target class names for labeling.
    """
    for feature in features_to_plot:
        plt.figure(figsize=(12, 5))

        # Histogram
        plt.subplot(1, 2, 1)
        sns.histplot(X_features[feature], kde=True, bins=30, color='skyblue')
        plt.title(f'Distribution of {feature}')
        plt.xlabel(feature)
        plt.ylabel('Frequency')

        # Box Plot
        plt.subplot(1, 2, 2)
        sns.boxplot(y=X_features[feature], x=y_target, palette='muted')
        plt.title(f'Box Plot of {feature} by Diagnosis')
        plt.xlabel('Diagnosis')
        plt.ylabel(feature)
        plt.xticks(ticks=[0, 1], labels=target_names) # Use actual target names
        plt.tight_layout()
        plt.savefig(os.path.join(plots_path, f'{feature.replace(" ", "_")}_distribution.png'))
        plt.close()

def plot_correlation_heatmap(X_features: pd.DataFrame, plots_path: str):
    """
    Generates and saves a correlation matrix heatmap for features.

    Args:
        X_features (pd.DataFrame): The feature DataFrame.
        plots_path (str): Path to the directory where the plot should be saved.
    """
    plt.figure(figsize=(15, 12))
    correlation_matrix = X_features.corr()
    # Annot=False due to many features, heatmap gives general idea of correlations
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Matrix of Features')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_path, 'feature_correlation_heatmap.png'))
    plt.close()

def plot_pair_plot(df_with_target: pd.DataFrame, features_to_plot: list, plots_path: str):
    """
    Generates and saves a pair plot for a subset of features, colored by the target.

    Args:
        df_with_target (pd.DataFrame): DataFrame containing features and the target.
        features_to_plot (list): List of feature names to include in the pair plot.
        plots_path (str): Path to the directory where the plot should be saved.
    """
    if 'target' not in df_with_target.columns:
        raise ValueError("DataFrame must contain a 'target' column for hue.")

    sns.pairplot(df_with_target[features_to_plot + ['target']], hue='target', palette='Dark2', diag_kind='kde')
    plt.suptitle('Pair Plot of Top Correlated Features by Diagnosis', y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.98]) # Adjust rect to prevent suptitle overlap
    plt.savefig(os.path.join(plots_path, 'top_correlated_features_pairplot.png'))
    plt.close()

def plot_knn_decision_boundary_pca(knn_model, X_train_pca: np.ndarray, X_test_pca: np.ndarray, y_train: pd.Series, y_test: pd.Series, plots_path: str, target_names: list):
    """
    Visualizes the decision boundary of the KNN model using PCA for dimensionality reduction.

    This function expects PCA-transformed training and testing data. It
    trains a temporary KNN model on the 2D PCA transformed training data,
    and then plots the decision boundary along with the test data points.

    Args:
        knn_model: The trained K-Nearest Neighbors classifier model (used for params).
        X_train_pca (np.ndarray): 2D PCA-transformed training features.
        X_test_pca (np.ndarray): 2D PCA-transformed testing features.
        y_train (pd.Series): Training target variable.
        y_test (pd.Series): Testing target variable.
        plots_path (str): Path to the directory where the plot should be saved.
        target_names (list): List of class names for labeling (e.g., ['malignant', 'benign']).
    """
    # Re-train a temporary KNN model on the 2D PCA transformed training data.
    # We use the same best parameters as the original KNN model.
    temp_knn_model_2d = KNeighborsClassifier(n_neighbors=knn_model.n_neighbors,
                                             weights=knn_model.weights,
                                             metric=knn_model.metric)
    temp_knn_model_2d.fit(X_train_pca, y_train)

    # Create a meshgrid for plotting decision boundaries
    # Extend limits slightly to ensure the boundary covers all data points
    x_min, x_max = X_test_pca[:, 0].min() - 1, X_test_pca[:, 0].max() + 1
    y_min, y_max = X_test_pca[:, 1].min() - 1, X_test_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    # Predict class for each point in the meshgrid using the 2D KNN model
    Z = temp_knn_model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot the decision boundary
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdBu)

    # Plot the test data points
    scatter = plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1], c=y_test, cmap=plt.cm.RdBu, edgecolors='k', s=20)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('KNN Decision Boundary (2D PCA Projection)')
    # Create custom legend handles for the scatter plot classes
    # Removed 'num_columns' argument as it's not supported in older matplotlib versions
    handles, labels = scatter.legend_elements(prop="colors")
    plt.legend(handles, target_names, title="Diagnosis")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_path, 'knn_decision_boundary_pca.png'))
    plt.close()


def plot_roc_curve(all_models_roc_data: dict, plots_path: str):
    """
    Generates and saves a comparative ROC (Receiver Operating Characteristic) curve plot for all models.

    Args:
        all_models_roc_data (dict): A dictionary where keys are model names and values are
                                    dictionaries containing 'fpr' (False Positive Rate list),
                                    'tpr' (True Positive Rate list), and 'roc_auc' (AUC score).
        plots_path (str): Path to the directory where the plot should be saved.
    """
    plt.figure(figsize=(10, 8))
    for model_name, data in all_models_roc_data.items():
        fpr = np.array(data['fpr'])
        tpr = np.array(data['tpr'])
        roc_auc_score = data['roc_auc']
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc_score:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.50)') # Diagonal random classifier line
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_path, 'comparative_roc_curve.png'))
    plt.close()


if __name__ == '__main__':
    # Example usage for each plot type
    from sklearn.model_selection import train_test_split
    from scripts.data_loader import load_breast_cancer_dataset
    from scripts.preprocessing import scale_features
    # KNeighborsClassifier already imported
    from sklearn.linear_model import LogisticRegression # For ROC curve example
    from sklearn.preprocessing import StandardScaler # Added for PCA context in example

    # Setup dummy plots directory
    temp_plots_dir = "temp_plots_visualizer_test"
    os.makedirs(temp_plots_dir, exist_ok=True)

    X, y, target_names = load_breast_cancer_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

    # Dummy Confusion Matrix
    dummy_cm = np.array([[10, 1], [0, 9]])
    plot_confusion_matrix(dummy_cm, target_names, 'Sample Confusion Matrix', os.path.join(temp_plots_dir, 'sample_confusion_matrix.png'))
    print("Sample confusion matrix plot generated.")

    # Class Distribution Plot
    plot_class_distribution(y, temp_plots_dir)
    print("Sample class distribution plot generated.")

    # Feature Distribution Plots
    selected_features_for_dist_example = ['mean radius', 'mean texture']
    plot_feature_distributions(X, y, selected_features_for_dist_example, temp_plots_dir, target_names)
    print("Sample feature distribution plots generated.")

    # Correlation Heatmap
    plot_correlation_heatmap(X, temp_plots_dir)
    print("Sample correlation heatmap generated.")

    # Pair Plot
    X_with_target_example = pd.concat([X[['mean radius', 'mean texture', 'mean perimeter']], y], axis=1)
    plot_pair_plot(X_with_target_example, ['mean radius', 'mean texture', 'mean perimeter'], temp_plots_dir)
    print("Sample pair plot generated.")

    # KNN Decision Boundary Plot (requires a trained KNN model)
    knn_model_example = KNeighborsClassifier(n_neighbors=5)
    knn_model_example.fit(X_train_scaled, y_train) # Fit on scaled training data
    # Need PCA transformed data for the plotting function
    pca_example = PCA(n_components=2)
    X_train_pca_example = pca_example.fit_transform(X_train_scaled)
    X_test_pca_example = pca_example.transform(X_test_scaled)
    plot_knn_decision_boundary_pca(knn_model_example, X_train_pca_example, X_test_pca_example, y_train, y_test, temp_plots_dir, target_names)
    print("Sample KNN decision boundary plot generated.")

    # Comparative ROC Curve Plot (requires models that support predict_proba)
    lr_model_example = LogisticRegression(max_iter=200, solver='liblinear', C=1.0, random_state=42)
    lr_model_example.fit(X_train_scaled, y_train)

    # Generate dummy ROC data for example
    y_prob_knn = knn_model_example.predict_proba(X_test_scaled)[:, 1]
    fpr_knn, tpr_knn, _ = roc_curve(y_test, y_prob_knn)
    roc_auc_knn = auc(fpr_knn, tpr_knn)

    y_prob_lr = lr_model_example.predict_proba(X_test_scaled)[:, 1]
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    roc_auc_lr = auc(fpr_lr, tpr_lr)

    dummy_roc_data = {
        "K-Nearest Neighbors": {'fpr': fpr_knn.tolist(), 'tpr': tpr_knn.tolist(), 'roc_auc': roc_auc_knn},
        "Logistic Regression": {'fpr': fpr_lr.tolist(), 'tpr': tpr_lr.tolist(), 'roc_auc': roc_auc_lr}
    }
    plot_roc_curve(dummy_roc_data, temp_plots_dir)
    print("Sample comparative ROC curve plot generated.")

    # Clean up dummy plots directory
    # import shutil
    # shutil.rmtree(temp_plots_dir)

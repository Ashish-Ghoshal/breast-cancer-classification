import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from scripts.data_loader import load_breast_cancer_dataset
from scripts.preprocessing import scale_features
from scripts.model_trainer import train_and_tune_models
from scripts.evaluator import evaluate_models
from scripts.visualizer import plot_class_distribution, \
                                plot_feature_distributions, plot_correlation_heatmap, \
                                plot_pair_plot, plot_knn_decision_boundary_pca, \
                                plot_roc_curve # All plotting functions imported from visualizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler # Added for PCA context in main

# Define project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data") # Not strictly used if loading from sklearn, but good practice
MODELS_PATH = os.path.join(BASE_DIR, "models")
RESULTS_PATH = os.path.join(BASE_DIR, "results")
PLOTS_PATH = os.path.join(RESULTS_PATH, "plots")

# Ensure directories exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(MODELS_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(PLOTS_PATH, exist_ok=True)

def main():
    """
    Main function to orchestrate the machine learning pipeline for Breast Cancer Diagnosis.

    This function performs the following steps:
    1. Loads the Breast Cancer dataset.
    2. Performs extensive exploratory data analysis (EDA) and saves results/plots.
    3. Splits the data into training and testing sets.
    4. Scales the features using StandardScaler.
    5. Trains and hyperparameter tunes multiple classification models, saving the best ones.
    6. Evaluates the trained models and saves detailed metrics, including ROC data.
    7. Generates and saves various plots, including confusion matrices, a
       KNN decision boundary visualization using PCA, and a comparative ROC curve.
    """
    print("Starting Breast Cancer Diagnosis Project using K-Nearest Neighbors Classification...")

    # 1. Load Data
    X, y, target_names = load_breast_cancer_dataset()
    print("Dataset loaded successfully.")
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")

    # 2. Perform Enhanced EDA and save results/plots
    print("\n--- Performing Enhanced Exploratory Data Analysis (EDA) ---")
    eda_descriptive_stats = X.describe().to_dict()
    eda_class_distribution = y.value_counts().rename(index={0: 'malignant', 1: 'benign'}).to_dict()

    eda_results = {
        "dataset_shape": list(X.shape), # Converted to list for JSON compatibility
        "feature_names": list(X.columns),
        "target_name": y.name,
        "target_names_map": {str(i): name for i, name in enumerate(target_names)}, # Keys as strings for JSON
        "target_distribution": eda_class_distribution,
        "X_descriptive_statistics": eda_descriptive_stats
    }
    eda_results_path = os.path.join(RESULTS_PATH, "eda_results.json")
    with open(eda_results_path, 'w') as f:
        json.dump(eda_results, f, indent=4)
    print(f"Core EDA results saved to: {eda_results_path}")

    # EDA Visualizations
    plot_class_distribution(y, PLOTS_PATH)
    print("Class distribution plot saved.")

    # Select a subset of features for detailed distribution plots
    selected_features_for_dist = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
    plot_feature_distributions(X, y, selected_features_for_dist, PLOTS_PATH, target_names)
    print(f"Distribution plots for {len(selected_features_for_dist)} selected features saved.")

    plot_correlation_heatmap(X, PLOTS_PATH)
    print("Correlation matrix heatmap saved.")

    # Select top 4 features most correlated with the target for pair plot visualization
    X_with_target = pd.concat([X, y], axis=1)
    correlation_with_target = X.corrwith(y).abs().sort_values(ascending=False)
    top_correlated_features = correlation_with_target.index[:4].tolist()
    if len(top_correlated_features) >= 2:
        plot_pair_plot(X_with_target, top_correlated_features, PLOTS_PATH)
        print("Pair plot for top correlated features saved.")
    else:
        print("Not enough features for a meaningful pair plot with current selection.")


    print("EDA complete. All EDA plots saved.")

    # 3. Split Data
    # Keep original X_train, y_train for consistent PCA plotting later
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("\nData split into training and testing sets.")
    print(f"Training set shape: {X_train.shape}, Testing set shape: {X_test.shape}")

    # 4. Scale Features
    X_train_scaled, X_test_scaled, scaler_params = scale_features(X_train, X_test)
    print("Features scaled successfully.")

    # Save preprocessing parameters
    preprocessing_results = {
        **scaler_params, # Include scaler params directly
        "train_test_split_ratio": 0.2,
        "random_state": 42,
        "stratify_target": True
    }
    preprocessing_results_path = os.path.join(RESULTS_PATH, "preprocessing_results.json")
    with open(preprocessing_results_path, 'w') as f:
        json.dump(preprocessing_results, f, indent=4)
    print(f"Preprocessing results saved to: {preprocessing_results_path}")

    # 5. Train and Tune Models
    # Pass MODELS_PATH to the training function so models can be saved
    # Use the directly scaled X_train_scaled and y_train (no SMOTE)
    trained_models, best_params_results = train_and_tune_models(X_train_scaled, y_train, MODELS_PATH)
    print("\nModels trained, hyperparameter tuned, and saved.")

    # Save best parameters and training results
    model_training_results_path = os.path.join(RESULTS_PATH, "model_training_results.json")
    with open(model_training_results_path, 'w') as f:
        json.dump(best_params_results, f, indent=4)
    print(f"Model training results saved to: {model_training_results_path}")

    # 6. Evaluate Models
    # Pass the original target names for evaluation and plotting
    # Capture all_models_roc_data returned by evaluate_models
    evaluation_metrics_results, all_models_roc_data = evaluate_models(trained_models, X_test_scaled, y_test, target_names, PLOTS_PATH)
    print("\nModels evaluated and confusion matrix plots generated.")

    # Save evaluation metrics
    evaluation_metrics_path = os.path.join(RESULTS_PATH, "evaluation_metrics.json")
    with open(evaluation_metrics_path, 'w') as f:
        json.dump(evaluation_metrics_results, f, indent=4)
    print(f"Evaluation metrics saved to: {evaluation_metrics_path}")

    # 7. Visualize Decision Boundaries for KNN using PCA (Objective 5)
    print("\n--- Visualizing Decision Boundaries for K-Nearest Neighbors (KNN) using PCA ---")
    if "K-Nearest Neighbors" in trained_models:
        # Re-initialize scaler and PCA for the boundary plot to ensure consistent transformation.
        # This uses the original X_train and X_test that were used for model training.
        temp_scaler = StandardScaler()
        X_train_scaled_for_pca_plot = temp_scaler.fit_transform(X_train) # Use original X_train
        X_test_scaled_for_pca_plot = temp_scaler.transform(X_test) # Use original X_test

        pca_for_boundary = PCA(n_components=2)
        X_train_pca_for_boundary = pca_for_boundary.fit_transform(X_train_scaled_for_pca_plot)
        X_test_pca_for_boundary = pca_for_boundary.transform(X_test_scaled_for_pca_plot)

        # Pass the original y_train and y_test for the plot
        plot_knn_decision_boundary_pca(trained_models["K-Nearest Neighbors"], X_train_pca_for_boundary, X_test_pca_for_boundary, y_train, y_test, PLOTS_PATH, target_names)
        print("KNN Decision Boundary plot saved.")
    else:
        print("KNN model not found in trained models. Skipping decision boundary plot.")

    # 8. Comparative ROC Curve Plot
    print("\n--- Generating Comparative ROC Curve Plot for all models ---")
    plot_roc_curve(all_models_roc_data, PLOTS_PATH)
    print("Comparative ROC Curve plot saved.")


    print("\nBreast Cancer Diagnosis Project completed successfully!")

if __name__ == "__main__":
    main()

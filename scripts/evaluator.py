import os
import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, auc # Import roc_curve, auc
from scripts.visualizer import plot_confusion_matrix # Only plot_confusion_matrix imported directly here

def evaluate_models(models: dict, X_test: pd.DataFrame, y_test: pd.Series, target_names: list, plots_path: str) -> tuple:
    """
    Evaluates trained classification models on the test set.

    Calculates various performance metrics for each model, including accuracy,
    precision, recall, F1-score, confusion matrix, classification report, and ROC AUC.
    Also generates and saves confusion matrix plots.

    Args:
        models (dict): Dictionary of trained model objects.
        X_test (pd.DataFrame): Scaled testing features.
        y_test (pd.Series): Testing target variable.
        target_names (list): List of class names for visualization and reporting.
        plots_path (str): Path to the directory where plots should be saved.

    Returns:
        tuple: A tuple containing:
            - evaluation_metrics_results (dict): A dictionary containing evaluation metrics for each model.
            - all_models_roc_data (dict): A dictionary containing FPR, TPR, and AUC for all models,
              structured for comparative ROC plotting.
    """
    evaluation_metrics_results = {}
    all_models_roc_data = {}

    print("Starting model evaluation...")
    for model_name, model in models.items():
        print(f"  Evaluating {model_name}...")
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        # For binary classification (Breast Cancer), 'weighted' average is suitable for metrics
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        roc_auc = "N/A" # Default to N/A if not calculable
        try:
            # For binary classification, predict_proba returns probabilities for [negative, positive] classes.
            # We need the probability of the positive class (index 1).
            y_prob = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
            # Store ROC data for comparative plot
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            all_models_roc_data[model_name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'roc_auc': roc_auc}

        except AttributeError:
            print(f"    Warning: {model_name} does not support predict_proba, skipping ROC AUC calculation.")
        except ValueError as e:
            print(f"    Warning: Could not calculate ROC AUC for {model_name}. Error: {e}")

        evaluation_metrics_results[model_name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc, # Renamed key to just 'roc_auc' as it's binary now
            "confusion_matrix": cm.tolist(), # Convert numpy array to list for JSON serialization
            "classification_report": class_report
        }

        print(f"    Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")

        # Generate and save confusion matrix plot using the imported function
        plot_title = f'Confusion Matrix for {model_name}'
        file_name = f'{model_name.replace(" ", "_").lower()}_confusion_matrix.png'
        plot_path = os.path.join(plots_path, file_name)
        plot_confusion_matrix(cm, target_names, plot_title, plot_path)

    print("All models evaluated.")
    return evaluation_metrics_results, all_models_roc_data

if __name__ == '__main__':
    # Example usage with dummy data
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from scripts.data_loader import load_breast_cancer_dataset
    from scripts.preprocessing import scale_features
    import matplotlib.pyplot as plt # Import for showing plots in example usage
    import numpy as np
    from scripts.visualizer import plot_roc_curve # Also need for example

    # Setup dummy paths for example
    temp_plots_dir = "temp_plots_evaluator_test"
    os.makedirs(temp_plots_dir, exist_ok=True)

    X, y, target_names = load_breast_cancer_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

    # Create dummy models for testing
    knn_model = KNeighborsClassifier(n_neighbors=5, weights='uniform', metric='euclidean')
    lr_model = LogisticRegression(max_iter=200, solver='liblinear', C=1.0, random_state=42)

    knn_model.fit(X_train_scaled, y_train)
    lr_model.fit(X_train_scaled, y_train)

    dummy_models = {
        "K-Nearest Neighbors": knn_model,
        "Logistic Regression": lr_model
    }

    eval_results, roc_data_example = evaluate_models(dummy_models, X_test_scaled, y_test, target_names, temp_plots_dir)

    print("\nExample Evaluation Results:")
    print(json.dumps(eval_results, indent=4))
    print(f"\nConfusion matrix plots saved to: {temp_plots_dir}")
    print("\nExample ROC Data:", roc_data_example)

    # Example of calling plot_roc_curve from here
    plot_roc_curve(roc_data_example, temp_plots_dir)
    print("Example comparative ROC curve plot generated.")

    # Clean up dummy plots directory
    # import shutil
    # shutil.rmtree(temp_plots_dir)

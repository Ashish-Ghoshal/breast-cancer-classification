import json
import joblib # Import joblib for model persistence
import os     # Import os for path manipulation

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_and_tune_models(X_train, y_train, models_path: str) -> tuple:
    """
    Trains and hyperparameter tunes multiple classification models using GridSearchCV,
    and saves the best trained model for each.
    Hyperparameter grids have been reverted to their previous ranges.

    Args:
        X_train (pd.DataFrame): Scaled training features.
        y_train (pd.Series): Training target variable.
        models_path (str): The directory path where trained models will be saved.

    Returns:
        tuple: A tuple containing:
            - trained_models (dict): Dictionary of trained model objects,
              where keys are model names and values are the best estimators.
            - best_params_results (dict): Dictionary of best parameters and
              cross-validation scores for each model.
    """
    trained_models = {}
    best_params_results = {}

    # Define models and their parameter grids for GridSearchCV.
    # GridSearchCV systematically works through multiple combinations of parameter
    # values, cross-validating each combination to determine which model parameters
    # perform best on the training data.
    # Hyperparameter grids reverted to previous successful ranges.
    model_configs = {
        "K-Nearest Neighbors": {
            "model": KNeighborsClassifier(),
            "params": {
                "n_neighbors": list(range(1, 21)),
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"]
            }
        },
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=200, solver='liblinear', random_state=42), # Reverted max_iter and C range
            "params": {
                "C": [0.01, 0.1, 1, 10, 100], # Reverted C range
                "solver": ["liblinear"]
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200], # Reverted n_estimators
                "max_depth": [None, 10, 20], # Reverted max_depth
                "min_samples_split": [2, 5]
            }
        },
        "Support Vector Machine": {
            "model": SVC(probability=True, random_state=42), # probability=True is needed for ROC AUC calculation
            "params": {
                "C": [0.1, 1, 10], # Reverted C range
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"] # Reverted gamma range
            }
        },
        "XGBoost": {
            "model": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42), # eval_metric set back to 'mlogloss' and reverted ranges
            "params": {
                "n_estimators": [50, 100, 200], # Reverted n_estimators
                "learning_rate": [0.01, 0.1, 0.2], # Reverted learning_rate
                "max_depth": [3, 5, 7] # Reverted max_depth
            }
        }
    }

    print("Starting model training and hyperparameter tuning...")
    for model_name, config in model_configs.items():
        print(f"  Training and tuning {model_name}...")
        grid_search = GridSearchCV(config["model"], config["params"], cv=5, scoring="accuracy", n_jobs=-1, verbose=0)
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        trained_models[model_name] = best_model
        best_params_results[model_name] = {
            "best_params": grid_search.best_params_,
            "best_cross_validation_score": grid_search.best_score_
        }
        print(f"  {model_name} - Best accuracy: {grid_search.best_score_:.4f}")

        # Save the trained model
        model_filename = f"{model_name.replace(' ', '_').lower()}_model.joblib"
        model_save_path = os.path.join(models_path, model_filename)
        joblib.dump(best_model, model_save_path)
        print(f"  Saved {model_name} model to {model_save_path}")

    print("All models trained, tuned, and saved.")
    return trained_models, best_params_results

if __name__ == '__main__':
    # Example usage with dummy data
    from sklearn.model_selection import train_test_split
    from scripts.data_loader import load_breast_cancer_dataset
    from scripts.preprocessing import scale_features
    import numpy as np # Added for simulated data

    # Define a temporary models path for example
    temp_models_dir = "temp_models_trainer_test"
    os.makedirs(temp_models_dir, exist_ok=True)

    X, y, _ = load_breast_cancer_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled, _, _ = scale_features(X_train, X_test)

    trained_models_example, best_params_example = train_and_tune_models(X_train_scaled, y_train, temp_models_dir)

    print("\nExample of trained models and best parameters:")
    for model_name, model in trained_models_example.items():
        print(f"Model: {model_name}")
        print(f"  Best Params: {best_params_example[model_name]['best_params']}")
        print(f"  Best CV Score: {best_params_example[model_name]['best_cross_validation_score']:.4f}")

    # Clean up dummy models directory
    # import shutil
    # shutil.rmtree(temp_models_dir)

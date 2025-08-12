import json
import joblib 
import os     

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_and_tune_models(X_train, y_train, models_path: str) -> tuple:
    """
    Trains and tunes multiple classifiers with GridSearchCV, saving the best model for each.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        models_path: Directory to save trained models.

    Returns:
        (dict, dict): Trained models and their best parameters with CV scores.
    """
    trained_models = {}
    best_params_results = {}

    # Define models and parameter grids for GridSearchCV tuning.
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
            "model": LogisticRegression(max_iter=200, solver='liblinear', random_state=42), 
            "params": {
                "C": [0.01, 0.1, 1, 10, 100], 
                "solver": ["liblinear"]
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200], 
                "max_depth": [None, 10, 20], 
                "min_samples_split": [2, 5]
            }
        },
        "Support Vector Machine": {
            "model": SVC(probability=True, random_state=42), # probability=True is needed for ROC AUC calculation
            "params": {
                "C": [0.1, 1, 10], 
                "kernel": ["linear", "rbf"],
                "gamma": ["scale", "auto"] 
            }
        },
        "XGBoost": {
            "model": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42), 
            "params": {
                "n_estimators": [50, 100, 200], 
                "learning_rate": [0.01, 0.1, 0.2], 
                "max_depth": [3, 5, 7] 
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

  

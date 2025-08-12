

# Breast Cancer Classification Project (K-Nearest Neighbors & Comparative Analysis)

This repository contains a machine learning pipeline for classifying breast cancer as either **malignant** or **benign** using the **K-Nearest Neighbors (KNN)** algorithm as the primary focus, alongside a comparative analysis with other popular classification models. The project covers data loading, extensive exploratory data analysis (EDA), preprocessing, model training with hyperparameter tuning, and comprehensive evaluation with various visualizations.

* * *

## Table of Contents

* [Project Overview](#project-overview)
* [Dataset](#dataset)
* [Project Structure](#project-structure)
* [Setup and Execution (Local)](#setup-and-execution-local)
    * [Prerequisites](#prerequisites)
    * [Step 1: Clone the Repository](#step-1-clone-the-repository)
    * [Step 2: Navigate to the Project Directory](#step-2-navigate-to-the-project-directory)
    * [Step 3: Create and Activate Conda Environment](#step-3-create-and-activate-conda-environment)
    * [Step 4: Run the Project](#step-4-run-the-project)
* [Setup and Execution (Google Colab)](#setup-and-execution-google-colab)
* [Key Findings and Results](#key-findings-and-results)
    * [Exploratory Data Analysis (EDA) Insights](#exploratory-data-analysis-eda-insights)
    * [Model Performance Summary](#model-performance-summary)
    * [Best Hyperparameters](#best-hyperparameters)
* [Visualizations](#visualizations)
* [Contributing](#contributing)
* [License](#license)

## Project Overview

The main objective of this project is to build and evaluate machine learning models for breast cancer diagnosis. We specifically focus on the K-Nearest Neighbors (KNN) algorithm, understanding its mechanics, and demonstrating its application in a real-world classification problem. Additionally, we compare its performance against Logistic Regression, Support Vector Machines, Random Forest, and XGBoost to identify the most effective model for this task.

Key stages of the pipeline include:

*   **Data Loading:** Retrieving the Breast Cancer Wisconsin (Diagnostic) dataset.
    
*   **Exploratory Data Analysis (EDA):** Understanding data distributions, correlations, and class balance.
    
*   **Preprocessing:** Scaling numerical features to standardize their range.
    
*   **Model Training & Tuning:** Implementing KNN and other classifiers, and optimizing their hyperparameters using GridSearchCV.
    
*   **Evaluation:** Assessing model performance using metrics like accuracy, precision, recall, F1-score, confusion matrices, and ROC AUC curves.
    
*   **Visualization:** Generating various plots to interpret data and model behavior, including decision boundaries for KNN.
    

* * *

## Dataset

This project utilizes the **Breast Cancer Wisconsin (Diagnostic) Dataset**, available through `scikit-learn`. This dataset contains features computed from digitized images of a fine needle aspirate (FNA) of a breast mass. Each instance is classified as either:

*   **Malignant (0)**
    
*   **Benign (1)**
    

The dataset consists of 569 instances with 30 features, providing a solid foundation for classification tasks.

* * *

## Project Structure

The repository is organized to ensure clarity and modularity:

breast-cancer-classification/
    ├── data/                    # (Empty, for future raw data if applicable)
    ├── models/                  # Stores trained machine learning models (.joblib files)
    ├── results/                 # Stores JSON files of EDA, preprocessing, and evaluation results
    │   └── plots/               # Stores all generated plots (PNG images)
    ├── scripts/
    │   ├── data_loader.py       # Handles dataset loading
    │   ├── preprocessing.py     # Contains functions for data preprocessing (e.g., scaling)
    │   ├── model_trainer.py     # Manages model training and hyperparameter tuning
    │   ├── evaluator.py         # Performs model evaluation and metric calculation
    │   └── visualizer.py        # Contains all plotting functions for EDA and model results
    ├── main.py                  # The main script to run the entire ML pipeline
    ├── environment.yml          # Conda environment file for dependency management
    ├── requirements.txt         # Pip requirements file for dependency management
    └── README.md                # This project README file

* * *

## Setup and Execution (Local)

Follow these steps to set up and run the project on your local machine.

### Prerequisites

*   **Git**: [Download Git](https://git-scm.com/)
    
*   **Conda (Anaconda or Miniconda)**: [Download Miniconda](https://docs.conda.io/en/latest/miniconda.html) (Recommended for environment management)
    

### Step 1: Clone the Repository

Open your terminal or command prompt and clone the repository:

Bash

    git clone https://github.com/your-username/breast-cancer-classification.git

_(Replace `your-username` with your GitHub username if you've forked it)_

### Step 2: Navigate to the Project Directory

Change your current directory to the cloned repository:

Bash

    cd breast-cancer-classification

### Step 3: Create and Activate Conda Environment

Create a dedicated Conda environment using the `environment.yml` file to manage dependencies.

Bash

    conda env create -f environment.yml

Once created, activate the environment:

Bash

    conda activate knn_classification_env

_(If you prefer `pip` and `venv`, create a virtual environment `python -m venv venv`, activate it `source venv/bin/activate` (or `.\venv\Scripts\activate` on Windows), and then install dependencies `pip install -r requirements.txt`.)_

### Step 4: Run the Project

With the Conda environment activated, execute the main script:

Bash

    python main.py

The script will run the entire pipeline. You will see progress messages in your terminal, and all generated models, results (JSON), and plots (PNG) will be saved into the `models/` and `results/plots/` directories respectively within your project folder.

* * *

## Setup and Execution (Google Colab)

The project can also be run efficiently in Google Colab. The Colab workflow is broken down into multiple cells, each representing a logical step of the pipeline.

1.  **Open Google Colab:** Go to [colab.research.google.com](https://colab.research.google.com/).
    
2.  **Mount Google Drive:** Use the "Mount Drive" option or code to mount your Google Drive. This is where your project files (especially the `scripts` folder) and outputs will reside.
    
3.  **Create Project Folder Structure:** Ensure you have a folder structure like `/content/drive/MyDrive/elevate_proj/task_6/` and within it, subfolders like `scripts/`, `models_v1/`, `results_v1/`, and `results_v1/plots/`.
    
    *   You'll need to **upload the contents of your local `scripts` folder** (i.e., `data_loader.py`, `preprocessing.py`, `model_trainer.py`, `evaluator.py`, `visualizer.py`) into `/content/drive/MyDrive/elevate_proj/task_6/scripts/`.
        
4.  **Execute Cells Sequentially:** Run the provided Colab cells in the following order:
    
    *   **`colab-setup`**: Mounts Drive and creates necessary directories.
        
    *   **`colab-data-load-prep`**: Loads data, performs EDA, and preprocessing.
        
    *   **`colab-model-train-tune`**: Trains and tunes the models.
        
    *   **`colab-model-eval`**: Evaluates models and generates final plots.
        

* * *

## Key Findings and Results

After running the pipeline, the `results/` directory will contain detailed outputs. Here's a summary of the performance of the models based on the `evaluation_metrics.json` and `model_training_results.json` files generated by the pipeline:

### Exploratory Data Analysis (EDA) Insights

*   **Dataset Shape:** The dataset contains `(569, 30)` samples, meaning 569 patient records with 30 features each.
    
*   **Target Distribution:** The target variable (`diagnosis`) is reasonably balanced, with **357 benign (class 1)** cases and **212 malignant (class 0)** cases. This balance helps in training robust models.
    
*   **Feature Correlations:** A correlation heatmap reveals varying degrees of relationships between features. Features like `mean radius`, `mean perimeter`, `mean area`, `worst radius`, `worst perimeter`, and `worst area` show strong positive correlations among themselves and with the target variable, indicating their importance in distinguishing between benign and malignant tumors.
    

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| K-Nearest Neighbors | 0.9737 | 0.9737 | 0.9737 | 0.9736 | 0.9909 |
| Logistic Regression | 0.9825 | 0.9825 | 0.9825 | 0.9825 | 0.9957 |
| Support Vector Machine | 0.9825 | 0.9825 | 0.9825 | 0.9825 | 0.9937 |
| Random Forest | 0.9561 | 0.9561 | 0.9561 | 0.9560 | 0.9932 |
| XGBoost | 0.9561 | 0.9569 | 0.9561 | 0.9558 | 0.9931 |

*   **Top Performers:** **Logistic Regression** and **Support Vector Machine (SVM)** achieved the highest accuracy, precision, recall, and F1-score of approximately **98.25%**, along with excellent ROC AUC scores, indicating their strong ability to differentiate between classes.
    
*   **KNN Performance:** The K-Nearest Neighbors model also performed exceptionally well, with an accuracy of approximately **97.37%** and an ROC AUC of **0.9909**. This confirms KNN's effectiveness for this dataset when features are properly scaled.
    
*   **Tree-based Models:** Random Forest and XGBoost, while still strong, had slightly lower overall performance compared to Logistic Regression and SVM in this specific evaluation.
    

### Best Hyperparameters

The `model_training_results.json` file details the optimal hyperparameters found by GridSearchCV for each model:

*   **K-Nearest Neighbors:**
    
    *   `metric`: `euclidean`
        
    *   `n_neighbors`: `8`
        
    *   `weights`: `uniform`
        
    *   `Best Cross-Validation Score`: `0.9714`
        
*   **Logistic Regression:**
    
    *   `C`: `1`
        
    *   `solver`: `liblinear`
        
    *   `Best Cross-Validation Score`: `0.9802`
        
*   **Support Vector Machine:**
    
    *   `C`: `0.1`
        
    *   `gamma`: `scale`
        
    *   `kernel`: `linear`
        
    *   `Best Cross-Validation Score`: `0.9802`
        
*   **Random Forest:**
    
    *   `max_depth`: `None`
        
    *   `min_samples_split`: `2`
        
    *   `n_estimators`: `200`
        
    *   `Best Cross-Validation Score`: `0.9604`
        
*   **XGBoost:**
    
    *   `learning_rate`: `0.2`
        
    *   `max_depth`: `3`
        
    *   `n_estimators`: `100`
        
    *   `Best Cross-Validation Score`: `0.9714`
        

* * *

## Visualizations

The `results/plots/` directory will contain the following visualizations:

*   `class_distribution.png`: A bar chart showing the count of malignant vs. benign cases.
    
*   `[feature_name]_distribution.png`: Histograms and box plots for selected features (e.g., `mean_radius_distribution.png`), showing their distribution and relationship with the target variable.
    
*   `feature_correlation_heatmap.png`: A heatmap illustrating the correlation between all features.
    
*   `top_correlated_features_pairplot.png`: A pair plot for the top 4 features most correlated with the target, colored by diagnosis.
    
*   `[model_name]_confusion_matrix.png`: Confusion matrices for each trained model, visualizing true vs. predicted classifications.
    
*   `knn_decision_boundary_pca.png`: A plot showing the decision boundary of the KNN model after reducing dimensions with PCA.
    
*   `comparative_roc_curve.png`: An ROC curve plot comparing the performance of all trained models.
    

* * *

## Contributing

Feel free to fork this repository, open issues, or submit pull requests. Contributions are welcome!

* * *

## License

This project is open-source and available under the MIT License.

* * *
# ML Pipeline - MLOps Project

A complete machine learning operations (MLOps) pipeline demonstrating best practices for data versioning, model training, evaluation, and experiment tracking using industry-standard tools.

## 🎯 Project Overview

This project implements an end-to-end ML pipeline for binary classification using a Random Forest model. It demonstrates how to structure a production-ready ML project with proper data management, experiment tracking, and pipeline orchestration.

### Key Features

- **Data Version Control**: DVC for tracking datasets and pipeline artifacts
- **Experiment Tracking**: MLflow integration via DagShub for monitoring model performance
- **Pipeline Orchestration**: DVC pipeline automation for reproducible workflows
- **Configuration-Driven**: YAML-based configuration for easy parameter management
- **Metrics Tracking**: Comprehensive evaluation with accuracy, precision, recall, and F1-score

## 📊 Pipeline Architecture

The ML pipeline consists of three main stages:

```
Raw Data → Preprocessing → Model Training → Evaluation
```

### Stage 1: Preprocessing (`src/preprocess.py`)
- Loads raw data from `data/raw/data.csv`
- Performs train-test split (80-20 ratio)
- Applies StandardScaler normalization
- Generates preprocessed train and test datasets
- Outputs: `data/processed/train.csv`, `data/processed/test.csv`

### Stage 2: Training (`src/train.py`)
- Trains a Random Forest classifier on preprocessed data
- Further splits training data into train-validation sets (85-15 ratio)
- Logs hyperparameters and metrics to MLflow
- Saves trained model as pickle file
- Outputs: `models/model.pkl`

### Stage 3: Evaluation (`src/evaluate.py`)
- Evaluates model on test dataset
- Computes metrics: accuracy, precision, recall, F1-score
- Generates `reports/metrics.json`
- Logs model and metrics to MLflow for experiment tracking

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git
- DVC
- MLflow

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ML-Pipeline
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Initialize DVC:
```bash
dvc init
```

## 📋 Configuration

### params.yaml
Defines hyperparameters for model training and data splitting:

```yaml
data_split:
  test_size: 0.2           # 20% test set
  val_size: 0.15           # 15% validation set
  random_state: 42

train:
  n_estimators: 100        # Number of trees in forest
  max_depth: 5             # Maximum tree depth
  max_features: log2       # Feature selection strategy
  random_state: 42

hyperparam_tuning:
  n_estimators: [100, 150, 200]
  max_depth: [4, 5, 6]
  max_features: [log2, sqrt]
  cv: 5                    # Cross-validation folds
```

### configs/config.yaml
Specifies file paths and model configuration:

```yaml
data:
  raw_path: data/raw/data.csv
  train_path: data/processed/train.csv
  test_path: data/processed/test.csv

model:
  type: random_forest
  model_path: models/model.pkl

evaluation:
  metrics: [accuracy_score, precision_score, recall_score]
  report_path: reports/metrics.json
```

## 🔄 Running the Pipeline

### Execute Complete Pipeline

```bash
dvc repro
```

This runs all stages in sequence, automatically handling dependencies.

### Run Individual Stages

```bash
# Preprocessing
python src/preprocess.py

# Training
python src/train.py

# Evaluation
python src/evaluate.py
```

## 📊 Experiment Tracking with MLflow

The project integrates with MLflow via DagShub for centralized experiment tracking:

```bash
# View local MLflow experiments
mlflow ui
```

Then navigate to `http://localhost:5000` in your browser.

### Tracked Metrics
- **Training**: Accuracy, Precision, Recall
- **Evaluation**: Accuracy, Precision, Recall, F1-Score
- **Hyperparameters**: n_estimators, max_depth, max_features

## 📁 Project Structure

```
ML-Pipeline/
├── configs/
│   └── config.yaml              # File paths and model config
├── data/
│   ├── raw/
│   │   └── data.csv             # Original dataset
│   ├── processed/
│   │   ├── train.csv            # Preprocessed training data
│   │   └── test.csv             # Preprocessed test data
│   └── .gitignore
├── models/
│   ├── model.pkl                # Trained Random Forest model
│   └── .gitignore
├── reports/
│   ├── metrics.json             # Evaluation metrics
│   └── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocess.py            # Data preprocessing script
│   ├── train.py                 # Model training script
│   ├── evaluate.py              # Model evaluation script
│   └── utils.py                 # Utility functions
├── notebooks/                   # Jupyter notebooks for exploration
├── params.yaml                  # Parameters
├── dvc.yaml                     # DVC pipeline definition
├── dvc.lock                     # DVC dependency lock file
├── .dvc/                        # DVC configuration
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## 📦 Dependencies

- **scikit-learn**: Machine learning models and metrics
- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **mlflow**: Experiment tracking
- **dvc**: Data and pipeline versioning
- **dvc-s3**: S3 support for DVC (optional)
- **dagshub**: MLflow remote tracking
- **matplotlib**: Visualization
- **pyyaml**: YAML configuration parsing
- **python-dotenv**: Environment variable management

See `requirements.txt` for exact versions.

## 🔐 Environment Variables

Create a `.env` file in the project root with your DagShub credentials:

```
MLFLOW_TRACKING_URI=https://dagshub.com/<username>/ML-Pipeline.mlflow
```

## 📈 Model Performance

After running the pipeline, evaluation metrics are saved to `reports/metrics.json`:

```json
{
  "accuracy": 0.85,
  "precision": 0.82,
  "recall": 0.88,
  "f1_score": 0.85
}
```

## 🛠️ Development

### Adding New Features

1. Create new scripts in `src/` directory
2. Update `dvc.yaml` with new pipeline stages
3. Update parameters in `params.yaml` or `configs/config.yaml`
4. Run `dvc repro` to execute the updated pipeline

### Modifying Hyperparameters

Edit `params.yaml` and run:
```bash
dvc repro
```

DVC will automatically detect changes and re-run affected stages.

## 📊 Dataset

The project expects a CSV dataset with binary classification labels. The default configuration uses a 'Outcome' column as the target variable.

**Expected Format:**
- CSV file with feature columns and an 'Outcome' column (0/1)
- Replace `data/raw/data.csv` with your dataset

## 🤝 Contributing

1. Create a feature branch: `git checkout -b feature/improvement`
2. Make your changes
3. Commit with clear messages: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature/improvement`
5. Submit a pull request


## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Built with:** Python, scikit-learn, DVC, MLflow, and DagShub

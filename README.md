<div align="center">

# FedGT

### Identification of Malicious Clients in Federated Learning

**A machine-learning prototype for classifying client behaviour from network and resource-utilization features.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-lightgrey?logo=flask)](https://flask.palletsprojects.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Data-Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)

**Author:** [Naresh Kille](https://github.com/Nareshk-97)  
**Repository:** [Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation](https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

</div>

---

## 01. Project Overview

FedGT is a Python-based machine-learning prototype that classifies client records into behavioural categories using six numerical indicators associated with network performance and system-resource utilization. A trained Random Forest classifier performs the prediction.

The repository provides two user-facing interfaces:

- **Flask application:** A login page, a form-based prediction page, and an analytics dashboard.
- **Streamlit application:** An interactive interface for project information, predictions, and model/dataset analytics.

The model and metrics describe a six-class classification task. The labels include `Normal`, `Eavesdropping`, `Data Poisoning`, `Model Inversion`, `DDoS Participant`, and `Sybil Attack`.

### Scope Clarification

The repository title refers to federated learning and secure aggregation. However, the inspected implementation currently demonstrates **feature-based classification of client records**.

The code does not implement federated client training, communication between distributed clients, a secure aggregation protocol, cryptographic masking, or a group-testing protocol. These capabilities should be treated as research context rather than completed functionality.

## 02. At a Glance

| Item | Repository Evidence |
|---|---|
| Project | FedGT |
| Primary Task | Multiclass client-behaviour classification |
| Algorithm | `sklearn.ensemble.RandomForestClassifier` |
| Dataset File | `malicious_clients.csv` |
| Dataset Dimensions | 12,000 rows Ã— 7 columns |
| Input Features | 6 numeric columns |
| Target | `Label` |
| Classes | 6 |
| Training/Test Split | 80% / 20% |
| Split Random State | 42 |
| Number of Trees | 100 |
| Model Artifact | `model.pkl` |
| Metrics Artifact | `metrics.json` |
| Web Interface | Flask |
| Interactive Dashboard | Streamlit |
| Runtime Declaration | Python 3.11 |

The model accuracy should be interpreted as an evaluation result from the current dataset and training configuration, not as a guarantee of real-world detection performance.

## 03. Table of Contents

- [01. Project Overview](#01-project-overview)
- [02. At a Glance](#02-at-a-glance)
- [03. Table of Contents](#03-table-of-contents)
- [04. Problem Definition](#04-problem-definition)
- [05. Project Objectives](#05-project-objectives)
- [06. Solution Approach](#06-solution-approach)
- [07. Implemented Capabilities](#07-implemented-capabilities)
- [08. System Architecture](#08-system-architecture)
- [09. End-to-End Workflow](#09-end-to-end-workflow)
- [10. Dataset Engineering](#10-dataset-engineering)
- [11. Machine-Learning Architecture](#11-machine-learning-architecture)
- [12. Model Evaluation](#12-model-evaluation)
- [13. Feature Importance](#13-feature-importance)
- [14. Technology Stack](#14-technology-stack)
- [15. Application Architecture](#15-application-architecture)
- [16. Repository Structure](#16-repository-structure)
- [17. Installation and Environment Setup](#17-installation-and-environment-setup)
- [18. Running the Applications](#18-running-the-applications)
- [19. Model Artifacts and Reproducibility](#19-model-artifacts-and-reproducibility)
- [20. Security Considerations](#20-security-considerations)
- [21. Limitations and Engineering Considerations](#21-limitations-and-engineering-considerations)
- [22. Testing and Validation](#22-testing-and-validation)
- [23. Troubleshooting](#23-troubleshooting)
- [24. Author and Project Information](#24-author-and-project-information)
- [25. License and Acknowledgements](#25-license-and-acknowledgements)
- [26. Technical Evidence Checklist](#26-technical-evidence-checklist)

## 04. Problem Definition

Federated Learning (FL) is a distributed machine-learning approach in which multiple participants contribute to model training without necessarily transferring their raw local datasets to a central coordinator.

This architecture can reduce the need to centralize sensitive training data, but it introduces a distributed trust and security problem.

A participant may behave incorrectly or maliciously. Examples of threats discussed in the federated-learning security domain include:

- **Data Poisoning:** Manipulating training data to influence the learned model.
- **Model Poisoning:** Submitting manipulated model updates.
- **Eavesdropping:** Attempting to observe communications or information exchanged in a distributed system.
- **Model Inversion:** Attempting to infer information about training data from model outputs or parameters.
- **Sybil Attacks:** Presenting multiple identities to influence a distributed system.
- **Denial-of-Service Behaviour:** Disrupting service availability or consuming disproportionate resources.

These threats are not interchangeable. Some concern data or model integrity, some concern privacy, and others concern availability or participant identity.

### Problem Addressed by This Repository

The current implementation uses six numerical client indicators as input to a supervised Random Forest classifier. It returns one of six labels.

The project therefore provides a prototype classification interface for records associated with the above categories.

It does not currently demonstrate detection from live federated-learning traffic, inspection of encrypted updates, or identification of clients through a secure aggregation protocol.

## 05. Project Objectives

### Primary Objectives

- Build a multiclass classifier for the labels represented in the supplied dataset.
- Provide a reusable trained model for inference.
- Expose predictions through accessible user interfaces.
- Present stored dataset and model metrics in dashboards.

### Technical Objectives

- Load tabular data using Pandas.
- Separate input features from the `Label` target.
- Split data into training and test subsets.
- Train a Random Forest classifier.
- Persist the trained estimator with Joblib.
- Store selected metrics and feature-importance values as JSON.

### Security and Research Objectives

- Explore how client behaviour indicators may be used for classification.
- Provide a starting point for investigating malicious-client detection.
- Identify the additional protocol, privacy, and adversarial-testing work required for a federated deployment.

### Application Objectives

- Accept numerical client indicators through a Flask form.
- Provide a Streamlit prediction interface.
- Visualize class distribution and feature importance.

## 06. Solution Approach

The implemented pipeline is a conventional supervised-learning workflow:

1. Read the CSV dataset.
2. Use all columns except `Label` as model inputs.
3. Use `Label` as the target.
4. Split records with an 80/20 train-test split and `random_state=42`.
5. Train a Random Forest with 100 estimators and `random_state=42`.
6. Predict labels for the held-out test subset.
7. Calculate accuracy and a classification report.
8. Save the estimator to `model.pkl`.
9. Save accuracy, dataset size, class counts, and feature importances to `metrics.json`.
10. Load the artifacts in the Flask and Streamlit interfaces for prediction and visualization.

The training script calculates a classification report in memory. The metrics file should be checked against the current training output before reporting detailed evaluation metrics.

## 07. Implemented Capabilities

| Capability | Implementation Evidence | Result |
|---|---|---|
| CSV Ingestion | `train.py` with Pandas | Reads the training dataset |
| Feature/Target Separation | `df.drop('Label', axis=1)` and `df['Label']` | Six model inputs and one target |
| Train/Test Split | `train_test_split` | 80% training and 20% test |
| Random Forest Training | `RandomForestClassifier` | Trained multiclass estimator |
| Accuracy Calculation | `accuracy_score` | Accuracy value |
| Classification Report | `classification_report` | Calculated during training |
| Model Persistence | `joblib.dump` | `model.pkl` |
| Metrics Persistence | JSON serialization | `metrics.json` |
| Flask Prediction Form | `templates/index.html`, `/predict` | Form-based classification |
| Flask Login Flow | `/login`, `/logout` | Session-based demo login |
| Flask Dashboard | `/dashboard`, `templates/dashboard.html` | Accuracy, sample count, class and feature charts |
| Streamlit Prediction | `streamlit_app.py` | Interactive classification |
| Streamlit Dashboard | `streamlit_app.py` | Dataset distribution and feature-importance charts |

## 08. System Architecture

The following diagram reflects the project's machine-learning and application components. It does not imply that the Flask and Streamlit applications communicate with a federated coordinator.

```mermaid
flowchart TB
    subgraph Training["Offline Model Training Workflow"]
        CSV["malicious_clients.csv"]
        PREP["Pandas: Feature and Label Separation"]
        SPLIT["Train/Test Split"]
        RF["Random Forest Classifier"]
        EVAL["Model Evaluation"]
        MODEL["model.pkl"]
        METRICS["metrics.json"]

        CSV --> PREP
        PREP --> SPLIT
        SPLIT --> RF
        RF --> EVAL
        RF --> MODEL
        EVAL --> METRICS
    end

    subgraph Applications["Inference Applications"]
        FLASK["Flask Application"]
        STREAMLIT["Streamlit Application"]

        INPUT1["Six Numerical Form Inputs"]
        INPUT2["Six Numerical Widget Inputs"]

        PRED1["Random Forest Prediction"]
        PRED2["Random Forest Prediction"]

        DASH1["Flask Analytics Dashboard"]
        DASH2["Streamlit Analytics Dashboard"]

        FLASK --> INPUT1 --> PRED1
        STREAMLIT --> INPUT2 --> PRED2

        FLASK --> DASH1
        STREAMLIT --> DASH2
    end

    MODEL --> FLASK
    MODEL --> STREAMLIT

    METRICS --> DASH1
    METRICS --> DASH2
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| CSV Dataset | Supplies labelled records for model training |
| Pandas Preparation | Separates six input columns and the target |
| Train/Test Split | Creates training and evaluation subsets |
| Random Forest | Learns relationships between input indicators and labels |
| Evaluation | Calculates accuracy and classification metrics |
| `model.pkl` | Stores the fitted estimator |
| `metrics.json` | Supplies metrics and chart data to the interfaces |
| Flask | Serves login, prediction, and dashboard routes |
| Streamlit | Serves interactive home, prediction, and dashboard views |

## 09. End-to-End Workflow

### Training Lifecycle

1. **Dataset Ingestion:** `train.py` reads a CSV into a Pandas DataFrame.
2. **Data Inspection:** The training script uses the dataset columns but does not implement a separate validation or profiling stage.
3. **Feature Preparation:** All columns other than `Label` become model features.
4. **Target Separation:** `Label` is the supervised target.
5. **Dataset Splitting:** `train_test_split` uses `test_size=0.2` and `random_state=42`.
6. **Model Initialization:** A Random Forest classifier is created with 100 trees and random state 42.
7. **Training:** `fit` learns from the training subset.
8. **Evaluation:** Predictions are generated for the test subset; accuracy and a classification report are calculated.
9. **Serialization:** Joblib writes the trained model to `model.pkl`.
10. **Metrics Export:** The script writes selected metrics to `metrics.json`.

### Inference Lifecycle

11. **Model Loading:** The Flask and Streamlit applications load `model.pkl`.
12. **User Input:** Each interface collects six numerical values.
13. **Prediction:** The loaded estimator receives a single six-feature record.
14. **Result Presentation:** The predicted class is displayed in the relevant interface.
15. **Analytics:** The dashboards display values read from `metrics.json`.

```mermaid
flowchart TD
    A["Start"]
    B["Read Labelled CSV"]
    C["Separate Six Features and Label"]
    D["Split Training and Test Data"]
    E["Train Random Forest"]
    F["Predict Test Records"]
    G["Calculate Accuracy and Report"]
    H["Save model.pkl and metrics.json"]
    I["Launch Flask or Streamlit"]
    J["Collect Six Numerical Inputs"]
    K["Use Trained Estimator"]
    L["Predict One Class"]
    M["Display Prediction"]

    A --> B --> C --> D --> E
    E --> F --> G --> H
    H --> I --> J --> K --> L --> M
```
## 10. Dataset Engineering

### Dataset Inventory

| Property | Observed Value |
|---|---|
| File | `malicious_clients.csv` |
| Records | 12,000 |
| Columns | 7 |
| Numeric Input Columns | 6 |
| Target Column | `Label` |
| Number of Classes | 6 |

### Input Feature Schema

| Feature | Description |
|---|---|
| `Packet Loss Rate` | Packet-loss indicator |
| `Latency (ms)` | Network latency in milliseconds |
| `Upload Throughput (Mbps)` | Upload throughput |
| `Download Throughput (Mbps)` | Download throughput |
| `CPU Usage (%)` | CPU utilization |
| `Memory Usage (%)` | Memory utilization |
| `Label` | Classification target |

### Target Class Distribution

| Class Label | Records |
|---|---:|
| Eavesdropping | 6,075 |
| Data Poisoning | 2,089 |
| Model Inversion | 1,670 |
| DDoS Participant | 1,054 |
| Normal | 681 |
| Sybil Attack | 431 |
| **Total** | **12,000** |

The dataset contains an imbalanced class distribution. Eavesdropping represents the largest class, while Sybil Attack represents the smallest class.

### Data Preparation

The training pipeline performs the following operations:

1. Loads the CSV dataset using Pandas.
2. Separates input features and target labels.
3. Uses six numerical columns as model inputs.
4. Uses `Label` as the classification target.
5. Splits the dataset into training and testing subsets.
6. Trains the Random Forest classifier.
7. Evaluates the model using test data.

The training script uses stratified splitting to preserve class proportions across the training and testing subsets.

## 11. Machine-Learning Architecture

### Random Forest Classifier

FedGT uses the `RandomForestClassifier` algorithm from Scikit-learn.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a classification result.

### How Random Forest Works

1. Multiple decision trees are created during training.
2. Each tree learns patterns from the training dataset.
3. Individual trees generate predictions.
4. The forest combines predictions through voting.
5. The final predicted class is returned.

Random Forest is suitable for tabular classification tasks because it can learn nonlinear relationships and feature interactions without requiring feature scaling for its tree-splitting process.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Estimator | `RandomForestClassifier` |
| Number of Trees | 100 |
| Random State | 42 |
| Training Split | 80% |
| Testing Split | 20% |
| Input Features | 6 |
| Output Classes | 6 |
| Parallel Processing | `n_jobs=-1` |

### Prediction Features

The model expects six numerical input values in the following order:

1. Packet Loss Rate
2. Latency (ms)
3. Upload Throughput (Mbps)
4. Download Throughput (Mbps)
5. CPU Usage (%)
6. Memory Usage (%)

The model returns one of the six learned classification labels.

## 12. Model Evaluation

### Evaluation Configuration

The training script divides the dataset into training and testing subsets using an 80/20 split.

| Evaluation Property | Value |
|---|---:|
| Total Dataset Records | 12,000 |
| Training Samples | 9,600 |
| Testing Samples | 2,400 |
| Random State | 42 |
| Model | Random Forest |
| Number of Estimators | 100 |

### Model Performance

The latest training execution produced the following accuracy:

| Metric | Result |
|---|---:|
| Accuracy | 0.99625 |
| Accuracy Percentage | **99.625%** |
| Correct Predictions | 2,391 |
| Incorrect Predictions | 9 |
| Total Test Samples | 2,400 |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| DDoS Participant | 1.0000 | 0.9858 | 0.9928 |
| Data Poisoning | 0.9882 | 1.0000 | 0.9941 |
| Eavesdropping | 0.9992 | 1.0000 | 0.9996 |
| Model Inversion | 0.9911 | 0.9970 | 0.9940 |
| Normal | 1.0000 | 1.0000 | 1.0000 |
| Sybil Attack | 1.0000 | 0.9419 | 0.9701 |

### Confusion Matrix

The confusion matrix is generated using the following class order:

1. DDoS Participant
2. Data Poisoning
3. Eavesdropping
4. Model Inversion
5. Normal
6. Sybil Attack

```text
[
  [208,   1,   0,   2,   0,   0],
  [  0, 418,   0,   0,   0,   0],
  [  0,   0, 1215,  0,   0,   0],
  [  0,   0,   1, 333,   0,   0],
  [  0,   0,   0,   0, 136,   0],
  [  0,   4,   0,   1,   0,  81]
]
```

### Evaluation Interpretation

The model achieved 99.625% accuracy on the current test split.

However, accuracy alone does not establish real-world malicious-client detection performance. Dataset provenance, possible data leakage, class imbalance, and independent external validation should be considered before making production-level claims.

## 13. Feature Importance

The Random Forest classifier calculates feature importance values to indicate how much each feature contributes to reducing impurity across the trained decision trees.

### Feature Importance Results

| Feature | Importance | Percentage |
|---|---:|---:|
| CPU Usage (%) | 0.3247 | 32.47% |
| Memory Usage (%) | 0.2568 | 25.68% |
| Packet Loss Rate | 0.1660 | 16.60% |
| Latency (ms) | 0.1598 | 15.98% |
| Download Throughput (Mbps) | 0.0477 | 4.77% |
| Upload Throughput (Mbps) | 0.0450 | 4.50% |

### Observations

- CPU Usage has the highest feature-importance value.
- Memory Usage is the second most important feature.
- Packet Loss Rate and Latency also contribute significantly.
- Upload and Download Throughput have comparatively lower importance values.

Feature importance describes how the trained model uses features. It does not establish causation or prove that a feature independently identifies malicious behaviour.

## 14. Technology Stack

| Layer | Technology | Responsibility |
|---|---|---|
| Programming Language | Python 3.11 | Application and ML implementation |
| Machine Learning | Scikit-learn 1.3.2 | Random Forest training and prediction |
| Data Processing | Pandas 2.1.1 | Dataset loading and manipulation |
| Numerical Computing | NumPy 1.26.0 | Numerical operations |
| Model Persistence | Joblib | Model serialization and loading |
| Backend Framework | Flask 2.3.3 | Web routes and prediction interface |
| Interactive Dashboard | Streamlit 1.58.0 | Interactive application and visualizations |
| Visualization | Matplotlib / Altair / Chart.js | Data visualization |
| Data Storage | CSV | Dataset storage |
| Metrics Storage | JSON | Model evaluation and feature importance |
| Frontend | HTML and CSS | Web interface |
| Version Control | Git and GitHub | Source-code management |

### Python Dependencies

The project uses the following core libraries:

```text
Flask==2.3.3
streamlit==1.58.0
pandas==2.1.1
numpy==1.26.0
scikit-learn==1.3.2
joblib==1.3.2
Jinja2==3.1.2
matplotlib==3.11.2
altair==6.4.0
pyarrow==19.0.1
```

## 15. Application Architecture

FedGT provides two separate application interfaces: Flask and Streamlit.

### Flask Application

**Entry Point:** `App.py/app.py`

The Flask application provides a web-based interface for user authentication, client prediction, and analytics.

#### Flask Routes

| Route | Method | Functionality |
|---|---|---|
| `/` | GET | Redirects to login |
| `/login` | GET, POST | Displays login and processes authentication |
| `/index` | GET | Displays prediction interface |
| `/predict` | POST | Processes client inputs and predicts a class |
| `/dashboard` | GET | Displays analytics dashboard |
| `/logout` | GET | Ends the current session |

#### Flask Features

- Login interface.
- Session-based authentication flow.
- Client behaviour prediction form.
- Random Forest model integration.
- Analytics dashboard.
- Model metrics visualization.
- Prediction result presentation.

The Flask application uses HTML templates stored in the `templates/` directory.

### Streamlit Application

**Entry Point:** `streamlit_app.py`

The Streamlit application provides an interactive dashboard and prediction interface.

#### Streamlit Modules

| Module | Functionality |
|---|---|
| Home | Project introduction and overview |
| Prediction | Accepts six numerical client indicators |
| Dashboard | Displays model metrics and dataset analytics |

#### Streamlit Features

- Interactive prediction inputs.
- Real-time model inference.
- Model accuracy display.
- Dataset class distribution.
- Feature-importance visualization.
- Model performance information.

Both applications use the trained model and metrics artifacts. They operate as separate application entry points.

## 16. Repository Structure

The current repository structure is:

```text
FedGT-GitHub/
â”‚
â”œâ”€â”€ App.py/
â”‚   â””â”€â”€ app.py
â”‚
â”œâ”€â”€ templates/
â”‚   â”œâ”€â”€ dashboard.html
â”‚   â”œâ”€â”€ index.html
â”‚   â”œâ”€â”€ login.html
â”‚   â””â”€â”€ Readme
â”‚
â”œâ”€â”€ malicious_clients.csv
â”‚
â”œâ”€â”€ metrics.json
â”œâ”€â”€ model.pkl
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ runtime.txt
â”œâ”€â”€ streamlit_app.py
â”œâ”€â”€ train.py
â””â”€â”€ .gitignore
```

### File Descriptions

| File / Directory | Description |
|---|---|
| `App.py/app.py` | Flask backend application |
| `templates/dashboard.html` | Flask analytics dashboard |
| `templates/index.html` | Prediction interface |
| `templates/login.html` | Login interface |
| `malicious_clients.csv` | Dataset used for model training |
| `model.pkl` | Serialized Random Forest model |
| `metrics.json` | Stored model evaluation metrics and feature importance |
| `train.py` | Model training and evaluation script |
| `streamlit_app.py` | Streamlit application |
| `requirements.txt` | Python dependency definitions |
| `runtime.txt` | Python runtime declaration |
| `.gitignore` | Git exclusion rules |
| `README.md` | Project documentation |

## 17. Installation and Environment Setup

### Prerequisites

Make sure the following software is installed:

- Python 3.11
- Git
- Visual Studio Code (recommended)
- pip
- Windows PowerShell

### Step 1: Clone the Repository

```powershell
git clone https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation.git
```

### Step 2: Navigate to the Project

```powershell
cd FedGT-GitHub
```

If you cloned the repository using its original name, navigate into that cloned directory instead.

### Step 3: Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Step 5: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 6: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 7: Verify Installation

```powershell
python --version
pip check
```

### Step 8: Verify Project Files

```powershell
Test-Path .\model.pkl
Test-Path .\metrics.json
Test-Path .\malicious_clients.csv
Test-Path .\streamlit_app.py
Test-Path .\App.py\app.py
```

All required application and model files should be available before starting the applications.

## 18. Running the Applications

FedGT supports two independent ways to run the application.

### Option 1: Run Flask Application

Make sure the virtual environment is activated and execute:

```powershell
python .\App.py\app.py
```

The Flask development server runs locally at:

```text
http://127.0.0.1:5000
```

Open the address in your browser to access the application.

Available pages:

- Login
- Prediction
- Dashboard
- Logout

### Option 2: Run Streamlit Application

Open another PowerShell terminal and navigate to the project directory.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the Streamlit application:

```powershell
python -m streamlit run streamlit_app.py
```

The application normally opens at:

```text
http://localhost:8501
```

Available sections:

- Home
- Prediction
- Dashboard

### Running the Training Script

To train the model again using the dataset:

```powershell
python train.py
```

The training script:

1. Loads the dataset.
2. Separates features and labels.
3. Splits the dataset.
4. Trains the Random Forest classifier.
5. Evaluates model performance.
6. Saves the trained model as `model.pkl`.
7. Saves evaluation metrics as `metrics.json`.

**Important:** Run the training command from the project root, where `malicious_clients.csv` is located.

### Application Execution Summary

| Application | Command | Local Address |
|---|---|---|
| Flask | `python .\App.py\app.py` | `http://127.0.0.1:5000` |
| Streamlit | `python -m streamlit run streamlit_app.py` | `http://localhost:8501` |
| Model Training | `python train.py` | Terminal output |

## 19. Model Artifacts and Reproducibility

FedGT uses serialized machine-learning artifacts to support model inference and dashboard visualization.

### `model.pkl`

The trained Random Forest classifier is saved using Joblib.

The artifact contains the trained model and supports predictions through both Flask and Streamlit applications.

**Model characteristics:**

- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Input features: 6
- Output classes: 6
- Random state: 42

### `metrics.json`

The metrics file stores model evaluation information generated during training.

The current training implementation saves:

- Model accuracy.
- Total dataset samples.
- Training and testing sample counts.
- Class distribution.
- Feature importance.
- Classification report.
- Confusion matrix.
- Confusion matrix class labels.

### Reproducibility Considerations

The following configurations support repeatable model training:

- A fixed random state of 42.
- An 80/20 train-test split.
- Stratification to preserve class proportions.
- A Random Forest model with 100 estimators.
- Pinned Python dependencies.

For reliable reproducibility, retain the dataset, model configuration, dependency versions, and generated evaluation artifacts together.

### Version Compatibility

The project uses Scikit-learn 1.3.2 and Joblib 1.3.2.

Serialized machine-learning models can be sensitive to library-version differences. Use compatible dependency versions when loading `model.pkl`.

**Security Note:** Only load trusted Joblib or pickle artifacts. Loading an untrusted serialized model can execute malicious code.

## 20. Security Considerations

### Federated Learning Security Context

Federated learning allows multiple participants to contribute to model training without necessarily sharing their raw local datasets with a central server.

However, distributed learning environments introduce security challenges, including:

- Data poisoning.
- Model poisoning.
- Eavesdropping.
- Model inversion.
- Sybil attacks.
- Denial-of-Service attacks.

Secure aggregation is designed to protect individual participant updates while allowing the server to obtain an aggregate result.

Secure aggregation and malicious-client detection are different security mechanisms. A complete federated-learning security solution may require additional techniques to identify malicious participants without exposing private client information.

### Security Considerations in FedGT

The current repository provides a machine-learning classification prototype and application interfaces.

It does not implement:

- Cryptographic secure aggregation.
- Encryption or masking of federated model updates.
- Federated client/server communication.
- Byzantine-robust aggregation.
- Group-testing-based client identification.
- Formal privacy guarantees.

### Application Security Recommendations

The following improvements should be considered before production deployment:

1. Store Flask secret keys in environment variables.
2. Replace hardcoded credentials with secure authentication.
3. Apply password hashing.
4. Enforce authentication on all protected routes.
5. Add CSRF protection to form submissions.
6. Disable Flask debug mode in production.
7. Validate numerical input values.
8. Configure secure session cookies.
9. Use HTTPS in deployment.
10. Keep dependencies updated and reviewed.

The current application should be considered a learning and demonstration prototype rather than a production-ready security platform.

## 21. Limitations and Engineering Considerations

| Area | Current Limitation | Engineering Consideration |
|---|---|---|
| Dataset Provenance | Dataset collection methodology is not documented | Document dataset source and generation process |
| Class Distribution | Dataset contains imbalanced classes | Monitor per-class evaluation metrics |
| Generalization | Independent external evaluation is not documented | Evaluate using separate datasets |
| Model Evaluation | Results depend on the current dataset and split | Perform additional validation |
| Federated Learning | Distributed client training is not implemented | Develop a multi-client federated experiment |
| Secure Aggregation | Cryptographic aggregation is not implemented | Investigate secure aggregation protocols |
| Authentication | Demo authentication requires security improvements | Introduce secure authentication |
| Route Protection | All sensitive routes need consistent authorization | Review route-level access controls |
| Dataset Validation | Input schema validation can be improved | Add dataset validation checks |
| Testing | Dedicated automated tests are limited or absent | Introduce unit and integration tests |
| Deployment | Development configuration is not production hardened | Use secure deployment configuration |
| Model Compatibility | Serialized models depend on library compatibility | Maintain compatible dependency versions |

### Important Considerations

The reported model accuracy should be interpreted carefully.

High accuracy on a test split does not automatically establish reliable detection of malicious clients in real-world federated-learning environments.

Dataset provenance, possible data leakage, class-wise performance, and external validation should be considered before making production-level claims.

## 22. Testing and Validation

Testing and validation are important for checking model performance and application reliability.

### Model Validation

The training script performs the following evaluation operations:

| Validation | Implementation |
|---|---|
| Dataset Loading | Pandas |
| Feature Separation | Pandas DataFrame operations |
| Training/Test Split | Scikit-learn |
| Model Training | Random Forest Classifier |
| Prediction | `model.predict()` |
| Accuracy Evaluation | `accuracy_score` |
| Classification Report | `classification_report` |
| Confusion Matrix | `confusion_matrix` |
| Feature Importance | `feature_importances_` |
| Model Persistence | Joblib |
| Metrics Persistence | JSON |

### Application Validation

The following areas should be checked when testing the application:

**Flask Application**

- Login page loads successfully.
- Valid login credentials are processed.
- Prediction page accepts numerical inputs.
- Model prediction is displayed.
- Dashboard displays model metrics.
- Logout ends the session.

**Streamlit Application**

- Home page loads successfully.
- Prediction inputs accept numerical values.
- Model predictions are displayed.
- Dashboard loads evaluation information.
- Charts display dataset and feature information.

### Recommended Testing Coverage

- Dataset schema validation.
- Missing-value validation.
- Numerical input validation.
- Model loading tests.
- Prediction output validation.
- Flask route testing.
- Streamlit application testing.
- Model reproducibility testing.
- Security and access-control testing.

No automated test results should be claimed unless the corresponding tests have actually been executed.

## 23. Troubleshooting

| Problem | Possible Cause | Suggested Solution |
|---|---|---|
| `ModuleNotFoundError: flask` | Flask is not installed | Run `pip install Flask` |
| `ModuleNotFoundError: streamlit` | Streamlit is missing | Install project requirements |
| `ModuleNotFoundError: sklearn` | Scikit-learn is missing | Install `scikit-learn==1.3.2` |
| Dataset `FileNotFoundError` | Incorrect dataset path | Run commands from the project root |
| `model.pkl` not found | Model artifact is missing or path is incorrect | Verify the artifact location |
| `metrics.json` not found | Metrics file is missing | Verify the project directory |
| Flask template error | Template directory cannot be resolved | Run Flask from the project root |
| Model compatibility warning | Different Scikit-learn version | Use the compatible pinned version |
| Port 5000 already in use | Another process is using the port | Stop the process or change the Flask port |
| Port 8501 already in use | Another Streamlit process is running | Use another Streamlit port |
| PowerShell activation blocked | Execution policy restriction | Use process-scoped execution policy |
| Prediction error | Invalid or missing numerical inputs | Enter all six valid numerical values |

### Useful PowerShell Commands

Check Python version:

```powershell
python --version
```

Check installed dependencies:

```powershell
pip check
```

Install requirements:

```powershell
pip install -r requirements.txt
```

Run Flask:

```powershell
python .\App.py\app.py
```

Run Streamlit:

```powershell
python -m streamlit run streamlit_app.py
```

## 24. Author and Project Information

**Naresh Kille**

Computer Science and Engineering

### Technical Interests

- Python Development
- Artificial Intelligence
- Machine Learning
- Full Stack Development
- Software Engineering
- Data Science

### GitHub Profile

[Nareshk-97](https://github.com/Nareshk-97)

### Project Repository

[Identification of Malicious Clients in Federated Learning with Secure Aggregation](https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

## 25. License and Acknowledgements

No `LICENSE` file is currently documented in the project.

Until a license is added, the repository remains subject to applicable default copyright rules.

If an open-source release is intended, select an appropriate license and add the corresponding `LICENSE` file to the repository root.

### Acknowledgements

This project uses open-source Python libraries and machine-learning tools, including:

- Python
- Scikit-learn
- Flask
- Streamlit
- Pandas
- NumPy
- Joblib

These technologies support the development of the machine-learning model, data-processing workflow, and application interfaces.

## 26. Technical Evidence Checklist

This checklist summarizes the main project components and their implementation status.

| Technical Component | Evidence | Status |
|---|---|---|
| Python implementation | Python source files | Implemented |
| Random Forest classifier | `train.py` | Implemented |
| Six numerical input features | Dataset and model | Implemented |
| Six classification labels | Dataset and model | Implemented |
| Dataset loading | Pandas | Implemented |
| Training and testing split | `train.py` | Implemented |
| Model evaluation | Scikit-learn metrics | Implemented |
| Feature importance | `metrics.json` | Implemented |
| Model serialization | `model.pkl` | Implemented |
| Metrics serialization | `metrics.json` | Implemented |
| Flask application | `App.py/app.py` | Implemented |
| Flask login interface | `templates/login.html` | Implemented |
| Flask prediction interface | `templates/index.html` | Implemented |
| Flask analytics dashboard | `templates/dashboard.html` | Implemented |
| Streamlit application | `streamlit_app.py` | Implemented |
| Dataset visualization | Streamlit dashboard | Implemented |
| Feature-importance visualization | Application dashboards | Implemented |
| Secure aggregation protocol | No implementation identified | Not implemented |
| Federated client training | No implementation identified | Not implemented |
| Group-testing implementation | No implementation identified | Not implemented |
| Formal privacy guarantees | No implementation identified | Not implemented |
| Open-source license | No license file documented | Not declared |

---

<div align="center">

**FedGT â€” Machine Learning Prototype for Malicious-Client Classification**

Built by [Naresh Kille](https://github.com/Nareshk-97)

</div>

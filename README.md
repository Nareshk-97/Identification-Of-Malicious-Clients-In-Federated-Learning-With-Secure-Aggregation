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

FedGT is a Python-based machine-learning prototype that classifies client records into behavioural categories using six numerical indicators associated with network performance and system-resource utilization. A trained Random Forest classifier performs the prediction. The repository provides two user-facing interfaces:

- **Flask application:** a login page, a form-based prediction page, and an analytics dashboard.
- **Streamlit application:** a multipage-style interactive interface for project information, predictions, and model/dataset analytics.

The checked-in model and metrics describe a six-class classification task. The labels include `Normal`, `Eavesdropping`, `Data Poisoning`, `Model Inversion`, `DDoS Participant`, and `Sybil Attack`.

### Scope clarification

The repository title refers to federated learning and secure aggregation. However, the inspected implementation currently demonstrates **feature-based classification of client records**. The code inspected does not implement federated client training, communication between distributed clients, a secure aggregation protocol, cryptographic masking, or a group-testing protocol. Those capabilities should be treated as research context or future engineering work, not as completed functionality.

## 02. At a Glance

| Item | Repository evidence |
|---|---|
| Project | FedGT |
| Primary task | Multiclass client-behaviour classification |
| Algorithm | `sklearn.ensemble.RandomForestClassifier` |
| Dataset file | `malicious_clients.csv/malicious_clients.csv` |
| Dataset dimensions | 12,000 rows × 7 columns |
| Input features | 6 numeric columns |
| Target | `Label` |
| Classes | 6 |
| Training/test split | 80% / 20% |
| Split random state | 42 |
| Number of trees | 100 |
| Stored accuracy | 0.9975 (99.75%) |
| Model artifact | `model.pkl` |
| Metrics artifact | `metrics.json` |
| Web interface | Flask |
| Interactive dashboard | Streamlit |
| Runtime declaration | Python 3.11 |

The accuracy shown above is the value stored in the repository's `metrics.json`. It is not an independently reproduced benchmark or a guarantee of real-world detection performance.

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
- [22. Future Engineering Roadmap](#22-future-engineering-roadmap)
- [23. Testing and Validation](#23-testing-and-validation)
- [24. Troubleshooting](#24-troubleshooting)
- [25. Author and Project Information](#25-author-and-project-information)
- [26. License and Acknowledgements](#26-license-and-acknowledgements)
- [27. Technical Evidence Checklist](#27-technical-evidence-checklist)

## 04. Problem Definition

Federated Learning (FL) is a distributed machine-learning approach in which multiple participants contribute to model training without necessarily transferring their raw local datasets to a central coordinator. This architecture can reduce the need to centralize sensitive training data, but it introduces a distributed trust and security problem.

A participant may behave incorrectly or maliciously. Examples of threats discussed in the federated-learning security domain include:

- **Data poisoning:** manipulating training data to influence the learned model.
- **Model poisoning:** submitting manipulated model updates.
- **Eavesdropping:** attempting to observe communications or information exchanged in a distributed system.
- **Model inversion:** attempting to infer information about training data from model outputs or parameters.
- **Sybil attacks:** presenting multiple identities to influence a distributed system.
- **Denial-of-Service behaviour:** disrupting service availability or consuming disproportionate resources.

These threats are not interchangeable. Some concern data or model integrity, some concern privacy, and others concern availability or participant identity.

### Problem addressed by this repository

The current implementation uses six numerical client indicators as input to a supervised Random Forest classifier. It returns one of six labels. The project therefore provides a prototype classification interface for records associated with the above categories.

It does not currently demonstrate detection from live federated-learning traffic, inspection of encrypted updates, or identification of clients through a secure aggregation protocol.

## 05. Project Objectives

### Primary objectives

- Build a multiclass classifier for the labels represented in the supplied dataset.
- Provide a reusable trained model for inference.
- Expose predictions through accessible user interfaces.
- Present stored dataset and model metrics in dashboards.

### Technical objectives

- Load tabular data using Pandas.
- Separate input features from the `Label` target.
- Split data into training and test subsets.
- Train a Random Forest classifier.
- Persist the trained estimator with Joblib.
- Store selected metrics and feature-importance values as JSON.

### Security and research objectives

- Explore how client behaviour indicators may be used for classification.
- Provide a starting point for investigating malicious-client detection.
- Identify the additional protocol, privacy, and adversarial-testing work required for a federated deployment.

### Application objectives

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

The training script calculates a classification report in memory, but the checked-in `metrics.json` does not contain that report. The script persists accuracy, sample count, label counts, and feature-importance values.

## 07. Implemented Capabilities

| Capability | Implementation evidence | Result |
|---|---|---|
| CSV ingestion | `train.py` with Pandas | Reads the training dataset when its path is resolved |
| Feature/target separation | `df.drop('Label', axis=1)` and `df['Label']` | Six model inputs and one target |
| Train/test split | `train_test_split` | 80% training and 20% test |
| Random Forest training | `RandomForestClassifier` | Trained multiclass estimator |
| Accuracy calculation | `accuracy_score` | Accuracy value |
| Classification report calculation | `classification_report` | Computed during training; not persisted |
| Model persistence | `joblib.dump` | `model.pkl` |
| Metrics persistence | JSON serialization | `metrics.json` |
| Flask prediction form | `templates/index.html`, `/predict` | Form-based classification |
| Flask login flow | `/login`, `/logout` | Session-based demo login |
| Flask dashboard | `/dashboard`, `templates/dashboard.html` | Accuracy, sample count, class and feature charts |
| Streamlit prediction | `streamlit_app.py` | Interactive classification |
| Streamlit dashboard | `streamlit_app.py` | Dataset distribution and feature-importance charts |

## 08. System Architecture

The following diagram reflects the components found in the repository. It does not imply that the Flask and Streamlit applications communicate with a federated coordinator.

```mermaid
flowchart TB
    subgraph Training["Offline model-training workflow"]
        CSV["malicious_clients.csv"]
        PREP["Pandas: feature and label separation"]
        SPLIT["Train/test split<br/>80 / 20, random_state 42"]
        RF["Random Forest<br/>100 estimators"]
        EVAL["Accuracy and classification report"]
        MODEL["model.pkl"]
        METRICS["metrics.json"]
        CSV --> PREP --> SPLIT --> RF --> EVAL
        RF --> MODEL
        EVAL --> METRICS
    end

    subgraph Apps["Inference applications"]
        FLASK["Flask application"]
        STREAMLIT["Streamlit application"]
        INPUT1["Six numerical form inputs"]
        INPUT2["Six numerical widget inputs"]
        PRED1["Random Forest prediction"]
        PRED2["Random Forest prediction"]
        DASH1["Flask analytics dashboard"]
        DASH2["Streamlit analytics dashboard"]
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

### Component responsibilities

| Component | Responsibility |
|---|---|
| CSV dataset | Supplies labelled records for model training |
| Pandas preparation | Separates six input columns and the target |
| Train/test split | Creates training and evaluation subsets |
| Random Forest | Learns the relationship between input indicators and labels |
| Evaluation | Calculates accuracy and a classification report |
| `model.pkl` | Stores the fitted estimator |
| `metrics.json` | Supplies metrics and chart data to the interfaces |
| Flask | Serves login, prediction, and dashboard routes |
| Streamlit | Serves interactive home, prediction, and dashboard views |

## 09. End-to-End Workflow

### Training lifecycle

1. **Dataset ingestion:** `train.py` reads a CSV into a Pandas DataFrame.
2. **Data inspection:** the training script uses the dataset columns but does not implement a separate validation or profiling stage.
3. **Feature preparation:** all columns other than `Label` become model features.
4. **Target separation:** `Label` is the supervised target.
5. **Dataset splitting:** `train_test_split` uses `test_size=0.2` and `random_state=42`. Stratification is not specified.
6. **Model initialization:** a Random Forest classifier is created with 100 trees and random state 42.
7. **Training:** `fit` learns from the training subset.
8. **Evaluation:** predictions are generated for the test subset; accuracy and a classification report are calculated.
9. **Serialization:** Joblib writes the trained model to `model.pkl`.
10. **Metrics export:** the script writes selected metrics to `metrics.json`.

### Inference lifecycle

11. **Model loading:** the Flask and Streamlit applications load `model.pkl`.
12. **User input:** each interface collects six numerical values.
13. **Prediction:** the loaded estimator receives a single six-feature record.
14. **Result presentation:** the predicted class is displayed in the relevant interface.
15. **Analytics:** the dashboards display values read from `metrics.json`.

```mermaid
flowchart TD
    A["Start"] --> B["Read labelled CSV"]
    B --> C["Separate six features and Label"]
    C --> D["Split training and test data"]
    D --> E["Fit Random Forest"]
    E --> F["Predict test records"]
    F --> G["Calculate accuracy and report"]
    G --> H["Save model.pkl and metrics.json"]
    H --> I["Launch Flask or Streamlit"]
    I --> J["Collect six numerical inputs"]
    J --> K["Load/use trained estimator"]
    K --> L["Predict one class"]
    L --> M["Display prediction"]
```

## 10. Dataset Engineering

### Dataset inventory

| Property | Observed value |
|---|---|
| File | `malicious_clients.csv/malicious_clients.csv` |
| Records | 12,000 |
| Columns | 7 |
| Numeric input columns | 6 |
| Target column | `Label` |
| Missing values in inspected CSV | 0 across all seven columns |
| Data source/provenance | Not documented in the repository |
| Synthetic or real-world status | Not established by repository documentation |

### Input feature schema

| Feature | Data type | Description based on column name |
|---|---|---|
| `Packet Loss Rate` | Float | Packet-loss indicator |
| `Latency (ms)` | Float | Network latency in milliseconds |
| `Upload Throughput (Mbps)` | Float | Upload throughput |
| `Download Throughput (Mbps)` | Float | Download throughput |
| `CPU Usage (%)` | Float | CPU utilization |
| `Memory Usage (%)` | Float | Memory utilization |
| `Label` | String/object | Classification target |

The repository does not provide a formal measurement specification, collection methodology, units for packet-loss rate, or explanation of how labels were assigned. Feature descriptions above are therefore based on the CSV column names, not a verified data-collection protocol.

### Observed target distribution

The following counts were read directly from the supplied CSV:

| Class label | Records | Share |
|---|---:|---:|
| Eavesdropping | 6,075 | 50.63% |
| Data Poisoning | 2,089 | 17.41% |
| Model Inversion | 1,670 | 13.92% |
| DDoS Participant | 1,054 | 8.78% |
| Normal | 681 | 5.68% |
| Sybil Attack | 431 | 3.59% |
| **Total** | **12,000** | **100.00%** |

The class distribution is imbalanced. Eavesdropping accounts for approximately half of the records, while Sybil Attack is the smallest class. Accuracy alone may therefore hide weak performance on minority classes.

### Observed numerical ranges

| Feature | Minimum | Maximum |
|---|---:|---:|
| Packet Loss Rate | 0.0006 | 99.9925 |
| Latency (ms) | 0.0017 | 99.9901 |
| Upload Throughput (Mbps) | 0.0094 | 99.9972 |
| Download Throughput (Mbps) | 0.0008 | 99.9831 |
| CPU Usage (%) | 0.0012 | 99.9509 |
| Memory Usage (%) | 0.0031 | 99.9875 |

These are descriptive statistics from the checked-in CSV, not validated operational thresholds. The repository does not document whether the data represents real client telemetry, simulated records, or a particular experimental testbed.

### Data preparation and quality notes

The training script performs feature/target separation and a train/test split. It does not explicitly implement:

- Missing-value imputation.
- Duplicate-record checks.
- Outlier treatment.
- Feature scaling.
- Categorical encoding.
- Stratified splitting.
- Dataset schema validation.
- Independent external validation.

The inspected CSV contains no missing values, but this does not replace validation of future input files.

## 11. Machine-Learning Architecture

### Random Forest Classifier

The project uses `sklearn.ensemble.RandomForestClassifier`, an ensemble method that combines predictions from multiple decision trees.

At a high level:

1. A collection of decision trees is trained.
2. With bootstrap sampling enabled by default, each tree is fitted using a sampled training set.
3. At each split, a subset of features is considered according to the estimator configuration.
4. Each tree produces a class prediction.
5. The forest combines tree predictions through voting to produce the final class.

Random Forests can model nonlinear relationships and interactions in tabular data without requiring feature scaling for the tree-splitting process.

### Verified model configuration

| Parameter | Value | Evidence |
|---|---|---|
| Estimator | `RandomForestClassifier` | `train.py` and `model.pkl` |
| `n_estimators` | 100 | Training script and serialized estimator |
| `random_state` | 42 | Training script and serialized estimator |
| `criterion` | `gini` | Estimator default / serialized estimator |
| `max_depth` | `None` | Estimator default / serialized estimator |
| `min_samples_split` | 2 | Estimator default / serialized estimator |
| `min_samples_leaf` | 1 | Estimator default / serialized estimator |
| `max_features` | `sqrt` | Estimator default / serialized estimator |
| `bootstrap` | `True` | Estimator default / serialized estimator |
| Input feature count | 6 | Serialized estimator |
| Output classes | 6 | Serialized estimator |

Only `n_estimators` and `random_state` are explicitly passed in `train.py`; the other listed values are the estimator's effective defaults in the inspected artifact. They are not the result of a documented hyperparameter search.

### Prediction interface

The model expects six numerical values in this order:

1. Packet Loss Rate
2. Latency (ms)
3. Upload Throughput (Mbps)
4. Download Throughput (Mbps)
5. CPU Usage (%)
6. Memory Usage (%)

The prediction output is one of the estimator's learned class labels. The repository does not expose a calibrated risk score or a documented confidence threshold.

## 12. Model Evaluation

### Stored evaluation result

| Metric | Stored value |
|---|---:|
| Accuracy | 0.9975 |
| Accuracy as percentage | 99.75% |
| Evaluation split configured in training code | 20% |
| Total dataset records | 12,000 |

The accuracy value is read from the committed `metrics.json`. The training script computes accuracy on the test subset produced by its 80/20 split. The metrics file does not record the split indices, per-class precision/recall/F1, confusion matrix, or evaluation timestamp.

### Metrics implemented in training code

| Metric | Status |
|---|---|
| Accuracy | Calculated and persisted |
| Precision | Included in the in-memory classification report |
| Recall | Included in the in-memory classification report |
| F1-score | Included in the in-memory classification report |
| Confusion matrix | Not implemented in the inspected training script |
| Feature importance | Calculated and persisted |
| Cross-validation | Not implemented |
| External test-set evaluation | Not documented |

### Interpretation

The reported 99.75% accuracy is a result associated with the supplied artifact and its recorded training workflow. It should not be interpreted as proof of production-grade malicious-client detection.

A stronger evaluation should include stratified class-wise precision, recall, F1-score, a confusion matrix, repeated or cross-validation experiments, and an independently collected test set. It should also investigate whether the features or labels encode shortcuts that make the classification task easier than real-world detection.

## 13. Feature Importance

The checked-in `metrics.json` contains the following Random Forest feature-importance values:

| Feature | Importance | Relative contribution |
|---|---:|---:|
| CPU Usage (%) | 0.3214 | 32.14% |
| Memory Usage (%) | 0.2637 | 26.37% |
| Packet Loss Rate | 0.1712 | 17.12% |
| Latency (ms) | 0.1549 | 15.49% |
| Upload Throughput (Mbps) | 0.0452 | 4.52% |
| Download Throughput (Mbps) | 0.0435 | 4.35% |

CPU and memory utilization have the largest recorded impurity-based importance values in this model.

Feature importance describes how the fitted forest used features to reduce impurity across its trees. It does **not** establish causation, prove that a feature is a reliable security indicator, or show that changing a feature will change a client's maliciousness. Correlated inputs can also affect the interpretation of importance.

## 14. Technology Stack

| Layer | Technology | Responsibility |
|---|---|---|
| Language | Python 3.11 | Application and ML implementation |
| ML framework | Scikit-learn 1.3.2 | Random Forest training and evaluation |
| Data processing | Pandas 2.2.3 | CSV loading and DataFrame operations |
| Numerical computing | NumPy 1.26.4 | Numerical dependency |
| Model persistence | Joblib 1.3.2 | Model serialization and loading |
| Backend web framework | Flask | Routes, sessions, templates, prediction |
| Interactive dashboard | Streamlit 1.58.0 | Interactive pages, inputs, charts |
| Dashboard charting | Streamlit charts; Chart.js in Flask template | Data visualization |
| Metrics format | JSON | Persisted model and dataset metrics |
| Frontend templating | Jinja templates | Flask HTML rendering |

**Dependency note:** `Flask` is imported by `App.py/app.py` but is not listed in the supplied `requirements.txt`. Install Flask separately unless the dependency file is updated.

## 15. Application Architecture

### Flask application

**Entry point:** `App.py/app.py`

The Flask application loads `model.pkl` and `metrics.json` at startup and defines these routes:

| Route | Methods | Behaviour |
|---|---|---|
| `/` | GET | Redirects to `/login` |
| `/login` | GET, POST | Displays login form and checks hardcoded demo credentials |
| `/index` | GET | Displays the prediction page if a session user exists |
| `/predict` | POST | Reads six form values, invokes the model, and renders the result |
| `/dashboard` | GET | Displays metrics when a session user exists |
| `/logout` | GET | Clears the session user and redirects to login |

The prediction form is defined in `templates/index.html`. The dashboard is defined in `templates/dashboard.html` and uses Chart.js for charts.

**Authentication limitation:** the `/predict` route does not check for an authenticated session in the inspected code. The login credentials and Flask session secret are hardcoded in the application. These are development shortcuts and must be replaced before deployment.

### Streamlit application

**Entry point:** `streamlit_app.py`

The Streamlit application loads the same model and metrics artifacts. Its sidebar provides three views:

| View | Functionality |
|---|---|
| Home | Project introduction and listed capabilities |
| Prediction | Six numerical input widgets and a Predict button |
| Dashboard | Stored accuracy, sample count, class distribution, and feature importance |

The Streamlit interface is a separate application entry point; it does not call the Flask routes.

## 16. Repository Structure

The following tree reflects the uploaded ZIP archive:

```text
Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation/
│
├── App.py/
│   ├── app.py
│   └── Readme
│
├── malicious_clients.csv/
│   ├── malicious_clients.csv
│   └── Readme
│
├── templates/
│   ├── dashboard.html
│   ├── index.html
│   ├── login.html
│   └── Readme
│
├── metrics.json
├── model.pkl
├── requirements.txt
├── runtime.txt
├── streamlit_app.py
└── train.py
```

| File or directory | Purpose |
|---|---|
| `train.py` | Loads data, trains Random Forest, evaluates, saves artifacts |
| `malicious_clients.csv/malicious_clients.csv` | Dataset used by the training workflow |
| `model.pkl` | Serialized trained Random Forest model |
| `metrics.json` | Stored accuracy, sample count, label counts, feature importances |
| `streamlit_app.py` | Streamlit home, prediction, and dashboard views |
| `App.py/app.py` | Flask application and routes |
| `templates/login.html` | Flask login form |
| `templates/index.html` | Flask prediction form and result display |
| `templates/dashboard.html` | Flask analytics dashboard |
| `requirements.txt` | Pinned Python dependencies |
| `runtime.txt` | Declares Python 3.11 |
| `Readme` files | Present in the archive; empty in the inspected copies |

The repository currently uses directory names with `.py` and `.csv` suffixes (`App.py/` and `malicious_clients.csv/`). These are directories, not files.

## 17. Installation and Environment Setup

### Prerequisites

- Python 3.11
- Git
- pip
- Windows PowerShell (commands below use PowerShell syntax)

### Clone the repository

```powershell
git clone https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation.git
```

```powershell
cd Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation
```

### Create and activate a virtual environment

```powershell
py -3.11 -m venv venv
```

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install Flask
```

Flask is installed separately because it is imported by the Flask application but is absent from the checked-in dependency file.

### Verify the expected files

```powershell
Test-Path .\model.pkl
Test-Path .\metrics.json
Test-Path .\streamlit_app.py
Test-Path .\App.py\app.py
Test-Path .\malicious_clients.csv\malicious_clients.csv
```

The checked-in model and metrics allow the prediction applications to be launched without retraining, provided their dependencies and artifact compatibility are satisfied.

### Training-script dataset path issue

**Important:** the checked-in `train.py` calls:

```python
pd.read_csv('malicious_clients.csv')
```

But the uploaded repository contains the CSV at:

```text
malicious_clients.csv/malicious_clients.csv
```

As a result, running `python train.py` from the repository root will not resolve the CSV correctly. Before retraining, update the dataset-loading line in `train.py` to:

```python
df = pd.read_csv('malicious_clients.csv/malicious_clients.csv')
```

Then run:

```powershell
python train.py
```

This is a required source correction for the current directory layout; it has not been silently applied by this README.

## 18. Running the Applications

Run commands from the repository root so the relative paths to `model.pkl`, `metrics.json`, and `templates/` resolve as expected.

### Launch Flask

```powershell
python App.py/app.py
```

The application uses Flask's development server. The default local address is:

```text
http://127.0.0.1:5000
```

Available pages include:

- `/login`
- `/index`
- `/dashboard`

The root `/` redirects to `/login`.

### Launch Streamlit

Open a second PowerShell terminal, activate the same virtual environment, navigate to the repository root, and run:

```powershell
python -m streamlit run streamlit_app.py
```

Streamlit normally prints a local URL such as:

```text
http://localhost:8501
```

The interface provides Home, Prediction, and Dashboard views.

### Screenshots

No application screenshots were included in the inspected repository archive. Add genuine screenshots to a future `docs/screenshots/` directory if desired.

Suggested filenames:

```text
docs/
└── screenshots/
    ├── flask-login.png
    ├── flask-prediction.png
    ├── flask-dashboard.png
    ├── streamlit-home.png
    ├── streamlit-prediction.png
    └── streamlit-dashboard.png
```

After adding the images, embed them using relative Markdown links. Do not use placeholder images as if they were actual application captures.

## 19. Model Artifacts and Reproducibility

### `model.pkl`

The serialized Random Forest estimator is loaded by both application entry points using Joblib. The inspected artifact contains six input features and six output classes.

### `metrics.json`

The checked-in JSON contains:

- `accuracy`
- `total_samples`
- `label_counts`
- `feature_importance`

The dashboards use these values to display model accuracy, dataset size, class distribution, and feature importance.

### Reproducibility considerations

- The train/test split uses `random_state=42`.
- The Random Forest uses `random_state=42`.
- The split is not stratified in the current training script.
- No dataset version or checksum is recorded.
- No training timestamp or package lock file is included.
- The classification report is calculated but not saved.
- The dataset path must be corrected before the current training script can run from the repository root.

### Version compatibility

The repository pins scikit-learn 1.3.2 and Joblib 1.3.2. The supplied serialized model was created with scikit-learn 1.3.2. Loading it in a different scikit-learn version during inspection generated an `InconsistentVersionWarning`; an attempted estimator parameter inspection also failed because the installed version was different.

Use the repository's declared package versions when loading the supplied artifact. Scikit-learn does not guarantee that serialized estimators are portable across arbitrary versions. For long-term reproducibility, retain the training data, exact dependency versions, training configuration, and a repeatable model-generation procedure.

**Security note:** only load pickle/joblib artifacts from trusted sources. Deserializing an untrusted artifact can execute malicious code.

## 20. Security Considerations

### Federated-learning security context

Secure aggregation is a protocol family designed to let a server obtain an aggregate of participant updates without learning each participant's individual update in plaintext, subject to the protocol's assumptions and threat model.

Secure aggregation is not the same as malicious-client detection. In fact, hiding individual updates can make some forms of update inspection more difficult. Research systems may combine secure aggregation with additional mechanisms, such as group testing, to reason about malicious participants while preserving privacy properties.

### Security controls in the current repository

The inspected source provides a classification model and web interfaces. It does not implement:

- Cryptographic secure aggregation.
- Encryption or masking of federated model updates.
- Federated client/server communication.
- Client authentication for a distributed training protocol.
- Byzantine-robust aggregation.
- Group-testing-based client isolation.
- Privacy guarantees or formal threat-model verification.

### Application security issues to address

1. Replace the hardcoded Flask secret key with a strong environment-provided secret.
2. Replace hardcoded demo credentials with secure authentication and password hashing.
3. Enforce authentication on every protected route, including `/predict`.
4. Add CSRF protection to state-changing form submissions.
5. Disable Flask debug mode outside local development.
6. Validate numerical inputs, ranges, and request sizes.
7. Avoid exposing raw exception messages to end users.
8. Use HTTPS and secure cookie settings in deployment.
9. Restrict access to model and dataset artifacts.
10. Review dependencies and update them through a tested compatibility process.

The current application should be treated as a learning/prototype application, not as a hardened security product.

## 21. Limitations and Engineering Considerations

| Area | Current limitation | Recommended engineering improvement |
|---|---|---|
| Dataset provenance | Source and collection method are undocumented | Record source, generation method, schema, and license |
| Class balance | Class counts are uneven | Use stratified evaluation and per-class metrics |
| Generalization | No independent external test set is documented | Evaluate on data from separate clients or collection periods |
| Training pipeline | Dataset path does not match the current folder structure | Correct path handling and add validation |
| Evaluation | Only accuracy is persisted | Persist class-wise precision, recall, F1, and confusion matrix |
| Federated learning | No distributed client training is implemented | Add a multi-client FL experiment |
| Secure aggregation | No cryptographic protocol is implemented | Design, implement, and test a protocol with a stated threat model |
| Authentication | Hardcoded credentials and secret | Use secure configuration and authentication |
| Route protection | Prediction endpoint lacks session enforcement | Apply authorization consistently |
| Dependencies | Flask missing from requirements | Add and pin Flask after compatibility testing |
| Model compatibility | Serialized model is version-sensitive | Pin runtime and document artifact provenance |
| Testing | No test suite is included | Add unit, integration, and model validation tests |

The high stored accuracy should be interpreted cautiously until dataset provenance, label-generation logic, possible leakage, and external generalization are understood.

## 22. Future Engineering Roadmap

The following items are proposed enhancements. They are not claimed as implemented in the inspected repository.

### Phase 1 — Reliability and maintainability

- [ ] Correct dataset path handling.
- [ ] Add Flask to the dependency manifest.
- [ ] Move secrets and credentials into environment configuration.
- [ ] Add input validation and consistent error handling.
- [ ] Add structured logging.
- [ ] Add automated tests.
- [ ] Save complete evaluation reports and confusion matrices.

### Phase 2 — Machine-learning validation

- [ ] Add stratified train/test splitting.
- [ ] Perform cross-validation.
- [ ] Evaluate per-class precision, recall, and F1-score.
- [ ] Investigate class imbalance and suitable sampling strategies.
- [ ] Validate on independent client datasets.
- [ ] Add model versioning and experiment tracking.
- [ ] Compare Random Forest with appropriate baseline classifiers.

### Phase 3 — Federated-learning research

- [ ] Implement a coordinator and multiple simulated clients.
- [ ] Train local models on client-partitioned data.
- [ ] Implement and evaluate federated aggregation.
- [ ] Simulate malicious and benign client behaviour.
- [ ] Evaluate poisoning and Byzantine behaviours.
- [ ] Define a threat model and adversary capabilities.

### Phase 4 — Privacy-aware malicious-client identification

- [ ] Design a secure aggregation protocol.
- [ ] Evaluate privacy, correctness, and communication overhead.
- [ ] Investigate group-testing-based malicious-client identification.
- [ ] Study client trust scoring and robust aggregation.
- [ ] Measure detection performance under privacy constraints.

### Phase 5 — Deployment and operations

- [ ] Add a documented REST API.
- [ ] Containerize the application.
- [ ] Add CI checks and automated testing.
- [ ] Add monitoring and audit logs.
- [ ] Prepare a secure cloud deployment configuration.

## 23. Testing and Validation

No dedicated test files or test framework configuration were present in the inspected archive. The repository's training script performs a hold-out evaluation by calculating accuracy and a classification report.

### Validation currently present

| Validation | Evidence |
|---|---|
| Model training | `train.py` calls `fit` |
| Hold-out prediction | `train.py` calls `predict` on `X_test` |
| Accuracy | `accuracy_score` |
| Classification report | `classification_report` |
| Artifact persistence | Joblib and JSON writes |
| Automated unit tests | No test suite found |
| Flask integration tests | No test suite found |
| Streamlit UI tests | No test suite found |
| Federated protocol tests | No implementation or tests found |

### Recommended test coverage

- Dataset schema and required-column validation.
- Missing and non-finite input handling.
- Prediction input ordering and feature count.
- Model artifact loading.
- Expected output class membership.
- Flask route access-control tests.
- Streamlit prediction smoke tests.
- Training reproducibility tests.
- Per-class model evaluation.
- Security and adversarial robustness tests.

No claim is made that an automated test suite passed.

## 24. Troubleshooting

| Problem | Likely cause | Suggested action |
|---|---|---|
| `ModuleNotFoundError: flask` | Flask is absent from requirements | Run `pip install Flask` |
| `ModuleNotFoundError: streamlit` | Dependencies are not installed in the active environment | Activate the virtual environment and install requirements |
| Dataset `FileNotFoundError` | Training script path does not match the nested CSV location | Update the CSV path as described in Section 17 |
| `model.pkl` not found | Command launched from the wrong working directory or artifact missing | Run from repository root and verify the artifact |
| `metrics.json` not found | Metrics artifact missing or wrong working directory | Verify the file and launch from repository root |
| Template not found | Flask launched from a directory where `templates/` is not visible | Run the Flask command from repository root |
| Model deserialization warning | scikit-learn version differs from model creation version | Use the pinned version or retrain in the target environment |
| Port 5000 already in use | Another process occupies the Flask port | Stop that process or configure a different development port |
| Port 8501 already in use | Another Streamlit process occupies the port | Use `python -m streamlit run streamlit_app.py --server.port 8502` |
| PowerShell activation blocked | Execution policy prevents script activation | Use the process-scoped execution policy command in Section 17 |
| Flask prediction fails | Missing, invalid, or non-numeric form values | Submit all six numeric inputs and inspect server logs |

## 25. Author and Project Information

**Naresh Kille**  
GitHub: [Nareshk-97](https://github.com/Nareshk-97)

Professional interests:

- Python Development
- Artificial Intelligence
- Machine Learning
- Computer Vision
- Software Engineering

Project repository: [FedGT on GitHub](https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

## 26. License and Acknowledgements

No `LICENSE` file was present in the inspected repository archive. Therefore, no open-source license is declared by this README.

Until a license is added, the repository remains subject to applicable default copyright rules. Do not assume that others have permission to redistribute, modify, or use the project merely because it is publicly visible on GitHub.

If an open-source release is intended, choose a license, add the corresponding `LICENSE` file to the repository root, and update this section to match it.

## 27. Technical Evidence Checklist

This checklist distinguishes verified repository facts from missing or unimplemented areas.

| Technical claim | Evidence reviewed | Status |
|---|---|---|
| Random Forest is used | `train.py`, `model.pkl` | Verified |
| Six numerical input features | CSV columns, model metadata, both prediction interfaces | Verified |
| Six target classes | CSV labels and model metadata | Verified |
| 12,000 dataset records | CSV row count and `metrics.json` | Verified |
| 80/20 split and random state 42 | `train.py` | Verified |
| 100 estimators | `train.py`, serialized estimator | Verified |
| Stored accuracy is 99.75% | `metrics.json` | Verified as stored result |
| Feature importance is persisted | `metrics.json` | Verified |
| Flask routes listed in this README exist | `App.py/app.py` | Verified |
| Streamlit Home, Prediction, Dashboard views exist | `streamlit_app.py` | Verified |
| Flask dependency is declared | `requirements.txt` | Missing |
| Training CSV path resolves from repository root | `train.py` compared with archive tree | Mismatch |
| Automated test suite exists | Archive file inventory | Not found |
| Secure aggregation protocol exists | Source files inspected | Not found |
| Federated client training exists | Source files inspected | Not found |
| Group-testing implementation exists | Source files inspected | Not found |
| Dataset provenance is documented | Repository files inspected | Not documented |
| License file exists | Archive file inventory | Not found |

---

<div align="center">

**FedGT — Machine Learning Prototype for Malicious-Client Classification**

Built by [Naresh Kille](https://github.com/Nareshk-97)

</div>

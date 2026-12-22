# Customer Churn Prediction — End-to-End Machine Learning Project

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-B91C1C?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-7C3AED?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

An end-to-end Machine Learning project designed to identify customers at risk of churn in the telecommunications industry, optimize customer retention strategies, and minimize business costs through cost-sensitive decision-making.

The project covers the complete Machine Learning lifecycle, from exploratory data analysis and model development to experiment tracking, model serving through a REST API, and an interactive web application.

## Business Problem

Customer churn represents a significant challenge for telecommunications companies, as acquiring new customers can be more expensive than retaining existing ones.

The objective of this project is to identify customers likely to leave the company and support proactive retention strategies.

Rather than focusing exclusively on predictive accuracy, the project incorporates business costs into the classification decision to account for the financial impact of false negatives and false positives.

## Key Results

| Metric | Result |
|---|---:|
| Final Model | XGBoost |
| ROC-AUC | 0.8467 |
| Average Precision | 0.6619 |
| Optimized Recall | 95.19% |
| Optimized Classification Threshold | 0.08 |
| Simulated Cost Reduction | 61.24% |
| Additional Churners Detected | 159 |

The optimized classification threshold identifies 356 out of 374 churners in the held-out test set, compared with 197 using the default threshold.

## Application Preview

The interactive Streamlit application allows users to enter customer information, estimate churn probability, and identify customers who may require retention interventions.

### Customer Information Interface

The application collects demographic information, subscribed services, contract details, and billing information through an interactive form.

![Streamlit Application](reports/figures/screenshots/streamlit_interface.png)

### Real-Time Prediction

Customer data is submitted to the FastAPI backend, which applies the trained Machine Learning pipeline and returns the churn probability and predicted class.

![Churn Prediction Results](reports/figures/screenshots/streamlit_prediction.png)

In this example, the model estimates a churn probability of **66.40%**, classifying the customer as being at risk of churn based on the optimized classification threshold of 0.08.

## Dataset

The project uses the Telco Customer Churn dataset, containing customer demographic information, subscribed services, contract details, and billing information.

| Dataset Property | Value |
|---|---:|
| Total Customers | 7,043 |
| Original Variables | 21 |
| Predictive Features | 19 |
| Training Samples | 5,634 |
| Testing Samples | 1,409 |
| Target Variable | Churn |
| Problem Type | Binary Classification |

The customer identifier is excluded from the predictive features.

### Feature Categories

- Customer demographics: gender, senior citizen status, partner and dependents.
- Customer relationship: tenure.
- Subscribed services: phone, internet, security, technical support and streaming services.
- Contract information: contract type and paperless billing.
- Financial information: payment method, monthly charges and total charges.

## Project Workflow

### 1. Data Understanding and Exploration

- Dataset structure and data quality assessment.
- Missing values and data type analysis.
- Target distribution analysis.
- Exploratory analysis of customer behavior.
- Investigation of relationships between customer characteristics and churn.

### 2. Data Preprocessing

- Training and testing data separation.
- Business-rule-based handling of missing TotalCharges values.
- Categorical feature encoding using OneHotEncoder.
- Numerical feature transformation where required.
- Reusable preprocessing pipelines using ColumnTransformer and Scikit-learn Pipeline.
- Separation of model fitting and test evaluation to prevent data leakage.

### 3. Model Training and Optimization

- Machine Learning model comparison.
- Stratified five-fold cross-validation.
- Hyperparameter optimization.
- Model selection and generalization assessment.
- Final XGBoost training using optimized hyperparameters.

### 4. Model Evaluation

Model performance is evaluated using both statistical and business-oriented metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix
- Business Cost

### 5. Model Explainability

Model explainability analysis is performed to investigate the contribution of customer characteristics to churn predictions and support the interpretation of model behavior.

#### Global Feature Importance

SHAP values are used to quantify the contribution of individual features to model predictions and identify the most influential variables across customers.

![SHAP Global Feature Importance](reports/figures/shap_bar_plot.png)

#### Feature Impact on Predictions

The SHAP beeswarm plot illustrates how feature values influence model predictions, highlighting both the direction and magnitude of their contributions.

![SHAP Beeswarm Plot](reports/figures/shap_beeswarm_plot.png)

#### Individual Customer Explanation

Local explanations provide insight into why a specific customer receives a high churn risk score.

The waterfall plot illustrates how individual feature contributions move the model output away from its baseline value.

![SHAP Waterfall High-Risk Customer](reports/figures/shap_waterfall_high_risk.png)


### 6. Experiment Tracking and Model Management

MLflow is integrated into the training workflow to support reproducibility and model lifecycle management.

- Experiment tracking.
- Hyperparameter logging.
- Training and testing metrics logging.
- Model artifact management.
- Model versioning through MLflow Model Registry.
- PostgreSQL backend storage.
- Model reproducibility verification.


#### MLflow Experiment Tracking

MLflow is used to track Machine Learning experiments, record hyperparameters, log evaluation metrics, and store model artifacts.

A PostgreSQL database serves as the backend store for experiment metadata, supporting experiment traceability and reproducibility.

![MLflow Experiment Tracking](reports/figures/screenshots/mlflow_experiments.png)

#### MLflow Model Registry

The trained XGBoost pipeline is registered in the MLflow Model Registry to support model versioning, traceability, and lifecycle management.

Multiple model versions are maintained, and model aliases are used to identify selected versions independently of their version numbers.

![MLflow Model Registry](reports/figures/screenshots/mlflow_registry.png)




### 7. Modular Python Development

The original notebook-based workflow is refactored into reusable Python modules with dedicated responsibilities.

The implementation separates configuration, data loading, preprocessing, model construction, training, evaluation, prediction, and logging.

### 8. REST API Development

A FastAPI application exposes the trained Machine Learning pipeline through HTTP endpoints.

- Automatic request validation using Pydantic.
- Model loading at application startup.
- JSON-based communication.
- Prediction and probability generation.
- HTTP error handling.
- Interactive API documentation using Swagger UI.

### 9. Interactive Web Application

A Streamlit application provides a graphical interface for customer churn prediction.

Users can enter customer information, submit prediction requests, and visualize churn probabilities and predicted customer classes without interacting directly with Python code.

## Business-Oriented Threshold Optimization

The default classification threshold of 0.50 does not necessarily minimize business costs.

In this project, missing a customer who is likely to churn is assumed to be more expensive than unnecessarily targeting a customer who would otherwise stay.

### Business Cost Assumptions

| Classification Error | Business Interpretation | Assumed Cost |
|---|---|---:|
| False Negative | Missed churner | $500 |
| False Positive | Unnecessary retention action | $50 |

The total simulated business cost is calculated as:

**Total Cost = (False Negatives × 500) + (False Positives × 50)**

The classification threshold is optimized using out-of-fold predictions from the training data and subsequently evaluated on the held-out test set.

### Default vs. Optimized Threshold

| Metric | Default (0.50) | Optimized (0.08) |
|---|---:|---:|
| True Negatives | 937 | 491 |
| False Positives | 98 | 544 |
| False Negatives | 177 | 18 |
| True Positives | 197 | 356 |
| Accuracy | 80.48% | 60.11% |
| Precision | 66.78% | 39.56% |
| Recall | 52.67% | 95.19% |
| F1-score | 58.89% | 55.89% |
| Total Simulated Cost | $93,400 | $36,200 |

### Business Impact

- 159 additional churners identified.
- 159 fewer missed churners.
- $57,200 reduction in simulated misclassification costs.
- 61.24% reduction in total simulated business costs.

The optimized threshold prioritizes recall over precision, resulting in more false positives but substantially fewer missed churners.

This trade-off illustrates why a model with lower classification accuracy can deliver greater business value under specific cost assumptions.

These results are based on hypothetical business costs and do not represent realized financial savings.

## System Architecture

The application follows a modular architecture that separates the presentation layer, API layer, and Machine Learning logic.

**Streamlit Frontend**

↓ HTTP POST — JSON

**FastAPI REST API**

↓ Pydantic validation and data cleaning

**Prediction Pipeline**

↓ Preprocessing and XGBoost inference

**Business Decision Threshold**

↓ Probability and predicted class

**JSON Response → Streamlit Results**

The training workflow is managed separately using MLflow, PostgreSQL, and serialized model artifacts.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Optimization | Hyperparameter Tuning, Cross-Validation |
| Experiment Tracking | MLflow |
| Database | PostgreSQL |
| Model Serialization | Joblib |
| Backend | FastAPI, Uvicorn |
| Data Validation | Pydantic |
| Frontend | Streamlit |
| API Communication | Requests |
| Development Environment | Jupyter Notebook, Python Virtual Environment |

## Project Structure

- **api/** — REST API implementation
  - **main.py** — Application lifecycle and prediction endpoints
  - **schemas.py** — Request and response validation
- **app/** — Streamlit application
  - **app.py** — Interactive prediction interface
- **data/** — Raw and processed datasets
  - **raw/** — Original dataset
  - **processed/** — Training and testing datasets
- **models/** — Serialized Machine Learning artifacts
  - **xgboost_pipeline.joblib** — Trained prediction pipeline
  - **model_config.json** — Model configuration and business parameters
- **notebooks/** — Data analysis and model development
  - **01_data_understanding.ipynb**
  - **02_train_test_split.ipynb**
  - **03_exploratory_data_analysis.ipynb**
  - **04_data_preprocessing.ipynb**
  - **05_model_training.ipynb**
  - **06_hyperparameter_tuning.ipynb**
  - **07_model_evaluation.ipynb**
  - **08_model_explainability.ipynb**
  - **09_mlflow_experiment_tracking.ipynb**
- **reports/** — Evaluation results, figures and optimized hyperparameters
- **scripts/** — Utility scripts
  - **start_mlflow.py** — MLflow server initialization
- **src/** — Reusable Machine Learning modules
  - **config.py** — Centralized project configuration
  - **data.py** — Data loading and feature-target separation
  - **preprocessing.py** — Data cleaning and transformations
  - **model.py** — Model construction
  - **evaluation.py** — Statistical and business metrics
  - **train.py** — Training and MLflow integration
  - **predict.py** — Inference pipeline
  - **logger.py** — Centralized logging
- **.env.example** — Environment variable template
- **.gitignore** — Git exclusion rules
- **requirements.txt** — Python dependencies
- **README.md** — Project documentation

## Installation and Usage

### 1. Clone the Repository

    git clone https://github.com/Yara951/customer-churn-prediction.git
    cd customer-churn-prediction

### 2. Create a Virtual Environment

Python 3.11 is recommended to reproduce the development environment.

    python -m venv .venv

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Linux / macOS:

    source .venv/bin/activate

### 3. Install Dependencies

    python -m pip install -r requirements.txt

The development environment was tested locally on Windows. Platform-specific dependencies may require adjustments on other operating systems.

### 4. Start the FastAPI Server

Ensure that the trained model artifact is available at models/xgboost_pipeline.joblib.

    python -m uvicorn api.main:app --reload

| Service | URL |
|---|---|
| API Documentation | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/health |
| Prediction Endpoint | http://127.0.0.1:8000/predict |

### 5. Start the Streamlit Application

Open a second terminal, activate the virtual environment, and run:

    python -m streamlit run app/app.py

Access the application at:

    http://localhost:8501

The prediction application uses the locally serialized model and does not require an active MLflow or PostgreSQL server for inference.

## API Documentation

### Interactive API Documentation

The prediction service is exposed through a FastAPI REST API with automatically generated Swagger UI documentation.

The API provides dedicated endpoints for health monitoring and customer churn prediction, with request and response validation implemented using Pydantic.

![FastAPI Swagger Documentation](reports/figures/screenshots/fastapi_swagger.png)

### GET /health

Checks API availability and model loading status.

Expected response:

    {
        "status": "healthy",
        "model_loaded": true
    }

### POST /predict

Predicts the churn probability and customer classification.

Example request:

    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.90,
        "TotalCharges": 1078.80
    }

Example response:

    {
        "churn_probability": 0.663953959941864,
        "churn_prediction": 1
    }

| Output | Description |
|---|---|
| churn_probability | Estimated probability of customer churn |
| churn_prediction = 0 | Predicted non-churner |
| churn_prediction = 1 | Predicted churner |

## Model Training and Experiment Tracking

To reproduce the training workflow, prepare the processed datasets, optimized hyperparameters, and PostgreSQL environment.

Configure database credentials through a local .env file using .env.example as a template.

Start the MLflow tracking server:

    python scripts/start_mlflow.py

Run the training pipeline from a separate terminal:

    python -m src.train

Access the MLflow tracking interface at:

    http://127.0.0.1:5000

The training pipeline evaluates the model, logs experiment parameters and metrics, saves the trained pipeline locally, and registers a model version in MLflow Model Registry.

## Validation and Reproducibility

Manual validation checks were performed to verify:

- Model loading and artifact integrity.
- Input feature consistency.
- Prediction probability boundaries.
- Classification threshold behavior.
- Single-customer and batch prediction consistency.
- Feature ordering.
- Missing value handling.
- Business metric reproducibility.
- Prediction consistency between local and MLflow-registered models.
- API input validation and frontend integration.

## Project Status

The Machine Learning pipeline, experiment tracking infrastructure, REST API, and interactive web application have been implemented and validated in a local development environment.

Cloud deployment and production monitoring are outside the current project scope.

## Conclusion

This project demonstrates how Machine Learning can be integrated into a complete decision-support application by combining predictive modeling, business-oriented evaluation, reproducible experimentation, modular software development, and model serving.

The primary objective is not simply to predict customer churn, but to translate model predictions into actionable business decisions.

# Customer Churn Prediction

A machine learning project that estimates whether a telecom customer is likely to leave (churn) based on customer information such as contract type, tenure, monthly charges, and service-related details.

This project is built for **learning and portfolio demonstration**. It uses synthetic telecom customer data, so its results should not be treated as validated predictions about real customers.

## What Is Customer Churn?

Customer churn happens when a customer stops using a company's service.

For a telecom company, a customer may churn by cancelling their mobile, internet, or other subscription.

Understanding churn can help a business explore questions such as:

- Which customers may be more likely to leave?
- What customer characteristics are associated with churn?
- Which model performs better at identifying possible churn?
- How can a company investigate customer retention opportunities?

This project demonstrates how machine learning can be used to estimate churn probability from customer data.

## What This Project Actually Does

The project provides a complete basic machine learning workflow:

1. **Loads customer data** from the project's dataset.
2. **Preprocesses the data**, including numerical and categorical features.
3. **Trains two classification models**:
   - Logistic Regression
   - Random Forest
4. **Evaluates the models** using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
5. **Selects the better-performing model** based on the training script's model-selection metric.
6. **Saves the trained model and evaluation outputs** for reuse.
7. **Provides a Streamlit dashboard** where a user can enter customer details and receive:
   - Estimated churn probability
   - Predicted outcome (likely to churn / likely to stay)
   - Low, medium, or high demonstration risk category
8. **Displays model insights**, including model comparison, confusion matrix, and feature importance or coefficient magnitude when available.
9. **Records predictions in the current app session** and allows the user to download prediction reports and prediction history.

## How the Prediction Works

The user enters a customer profile in the dashboard. The saved machine learning pipeline processes the input and produces a churn probability.

For example, a probability of `0.72` means the model estimates a 72% churn probability for the supplied profile. It does **not** mean the customer is guaranteed to leave.

The dashboard groups probabilities into simple demonstration risk bands:

| Probability | Risk category |
|---|---|
| Below 30% | Low |
| 30% to below 60% | Medium |
| 60% or above | High |

These thresholds are illustrative and have not been validated for real business use.

## Machine Learning Models

### Logistic Regression
A classification algorithm that estimates the probability of a customer belonging to the churn class. It is a useful baseline model and can provide interpretable coefficients.

### Random Forest
An ensemble model that combines multiple decision trees. It can capture more complex relationships between customer features.

The training script compares both models and reports their performance on a held-out test set.

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Percentage of predictions that are correct |
| Precision | Of customers predicted to churn, how many actually belong to the churn class |
| Recall | Of customers who churned in the test data, how many the model identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Measures how well the model ranks churn cases above non-churn cases across thresholds |

Accuracy alone may not be enough for churn prediction. Precision and recall are also important because missing a churn customer and incorrectly flagging a customer can have different consequences.

## Dashboard Features

- Customer information input form
- Churn probability prediction
- Low / Medium / High risk display
- Model performance comparison
- Confusion matrix visualization
- Top feature importance or coefficient magnitude
- Prediction history for the current Streamlit session
- Downloadable prediction report in TXT format
- Downloadable prediction history in CSV format
- Project overview and educational-use notice

## Technology Stack

- **Python**
- **Pandas** – data loading and manipulation
- **NumPy** – numerical operations
- **Scikit-learn** – preprocessing, model training, and evaluation
- **Matplotlib** – visualizations
- **Joblib** – saving and loading the trained model
- **Streamlit** – interactive web dashboard
- **Pytest** – project tests

## Project Structure

```text
customer-churn-prediction/
├── app.py                     # Streamlit dashboard
├── train.py                   # Data processing, training, and evaluation
├── requirements.txt            # Python dependencies
├── README.md                  # Project documentation
├── LICENSE                    # Repository license
├── src/                       # Supporting source code
├── tests/                     # Automated tests
├── models/                    # Generated trained model files
└── outputs/                   # Generated metrics and visualizations
```

Generated folders or filenames may differ depending on the repository version and training configuration.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd customer-churn-prediction
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Train the Models

Run:

```bash
python train.py
```

The script trains and compares the models, prints the evaluation metrics, and saves the artifacts required by the dashboard.

Run training again if the model or generated outputs are missing.

## Launch the Dashboard

After training, run:

```bash
python -m streamlit run app.py
```

Then open the local address displayed in the terminal, usually:

```text
http://localhost:8501
```

Keep the terminal running while using the dashboard.

## Run Tests

```bash
pytest
```

## Example Results

In one local training run, the models were evaluated on 600 held-out test rows:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 72.50% | 59.30% | 71.83% | 64.97% | 79.02% |
| Random Forest | 71.83% | 59.24% | 66.20% | 62.53% | 76.44% |

In that run, Logistic Regression performed better on the reported metrics.

**Note:** These figures are from a particular run on synthetic data. Your results may vary depending on the dataset, random seed, code version, and train/test split. They should not be presented as real-world telecom performance.

## Limitations

- The dataset is synthetic and may not reflect real customer behavior.
- Model performance on synthetic data does not prove performance on real telecom data.
- The risk categories use illustrative probability thresholds.
- The app does not connect to a real telecom customer database.
- Prediction history is stored only in the current Streamlit session; it is not a permanent database.
- Feature importance and model coefficients describe patterns learned by the model; they do not prove causation.

## Future Improvements

Possible extensions include:

- Train and evaluate on a publicly available real-world telecom churn dataset.
- Improve feature engineering and hyperparameter tuning.
- Use cross-validation and calibration to evaluate probability estimates.
- Add model explainability using SHAP or permutation importance.
- Add a database for persistent prediction history.
- Add authentication and deploy the dashboard online.
- Add monitoring for data drift and model performance.

## Responsible Use

This project is intended for educational purposes and portfolio demonstration only.

Do not use its predictions to make real customer, financial, employment, or other consequential decisions without suitable real-world data, validation, fairness checks, privacy protections, and expert review.

## Attribution

This project was started from the repository used during the learning process. Please retain the original author's attribution and follow the license included in the repository.

If you forked or adapted the project, clearly describe the changes you personally made, such as dashboard improvements, model evaluation, documentation, testing, or deployment.

---

**Made for learning machine learning, model evaluation, and building an interactive data science application.**

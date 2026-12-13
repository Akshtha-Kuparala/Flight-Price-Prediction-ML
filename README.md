# Flight Price Prediction (Regression & Model Benchmarking)

An end-to-end machine learning pipeline built to predict airline ticket prices across **40,000 training records** and **10,000 test records**. The workflow covers exploratory data analysis (EDA), missing-value imputation, feature scaling and encoding, benchmarking seven regression algorithms, and hyperparameter tuning via `RandomizedSearchCV`.

---

## Key Highlights & Results

* **Dataset Overview:** 40,000 training rows and 12 features (`airline`, `flight`, `source`, `departure`, `stops`, `arrival`, `destination`, `class`, `duration`, `days_left`, and target `price`), with zero duplicate rows.
* **Preprocessing Pipeline:** Built a `scikit-learn` `ColumnTransformer` combining median imputation + `StandardScaler` for numerical features and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features (expanding to 880 encoded features).
* **Best Model:** **Random Forest Regressor** achieved the strongest validation performance with **R² = 0.9762**, **RMSE = 3506.15**, and **MAE = 1753.79**.

---

## Model Comparison (Validation Set)

| Rank | Model | RMSE | MAE | R² Score |
| :--- | :--- | :---: | :---: | :---: |
| 1 | **Random Forest Regressor** | **3506.15** | **1753.79** | **0.9762** |
| 2 | CatBoost Regressor | 3724.71 | 2178.18 | 0.9731 |
| 3 | Decision Tree Regressor | 4677.21 | 1988.60 | 0.9576 |
| 4 | Gradient Boosting Regressor | 5103.15 | 3057.90 | 0.9495 |
| 5 | Ridge Regression | 6360.74 | 4403.66 | 0.9216 |
| 6 | Lasso Regression | 6362.97 | 4406.44 | 0.9215 |
| 7 | Linear Regression | 6370.89 | 4419.83 | 0.9213 |

*(Results evaluated on an 80/20 train-validation split with `random_state=42`).*

---

## Hyperparameter Tuning

Top tree-based models were tuned using 3-fold `RandomizedSearchCV` (`scoring="r2"`):

* **Random Forest:** Best CV **R² = 0.9715** (`n_estimators=200`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=1`)
* **CatBoost:** Best CV **R² = 0.9632** (`iterations=800`, `depth=6`, `learning_rate=0.03`)
* **Decision Tree:** Best CV **R² = 0.9587** (`max_depth=None`, `min_samples_split=10`, `min_samples_leaf=4`)

---

## Repository Structure

* `flight_price_prediction.ipynb` — Full EDA, preprocessing, model benchmarking, and tuning notebook
* `requirements.txt` — Python dependencies
* `README.md` — Project documentation and benchmark results

---

## How to Run Locally

1. **Clone the repository:**

```bash
git clone https://github.com/Akshtha-Kuparala/Flight-Price-Prediction-ML.git
cd Flight-Price-Prediction-ML
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Run the notebook:**
   Open `flight_price_prediction.ipynb` in Jupyter Notebook, VS Code, or Kaggle and update the dataset path if running locally.

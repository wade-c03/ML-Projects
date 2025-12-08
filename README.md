# Predicting LeBron James Game Efficiency and Scoring

## Project Objective
The goal of this project is to demonstrate the **full machine learning workflow** on a real sports analytics problem.  
I built models to predict:
- **Points Per Possession (PPP)** – a measure of scoring efficiency.  
- **Points per Game (PTS)** – raw scoring output.  

This project showcases data cleaning, feature engineering, model development, hyperparameter tuning, and evaluation.  

---

## Dataset
- **Source**: NBA game logs for LeBron James, obtained via NBA Stats API.  
- **Note**: The dataset is **not pushed to GitHub** however it is able to be retrieved with API endpoints.  
- To reproduce results, run the provided notebook/script which downloads or queries the data automatically.  

---

## 🔎 Methodology Overview

### 1. Data Exploration and Cleaning
- Converted and sorted game dates.  
- Created contextual features: home/away, rest days, back‑to‑back indicator, game number in season, and the opponent.  
- Engineered efficiency metrics: FG%, FT%, True Shooting %, usage proxy.  
- Built rolling averages and standard deviations (3, 5, 10 games) to capture form and consistency.  
- Defined possessions and PPP and cleaned invalid values.  

![EDA Example](results/distribution_points.png)  
![EDA Example2](results/distribution_ppp.png)  


---

### 2. Model Development
I implemented three families of models to predict both **Points Per Possession (PPP)** and **Points per Game (PTS)**:

- **Baseline: Ridge Regression**  
  - Chosen for interpretability and as a linear benchmark.  
  - Ridge struggled with this dataset, producing negative R² values in time‑series CV for Points (≈ –6.40 ± 13.16).  
  - This confirmed that linear models could not capture the complex relationships in the engineered features.

- **Random Forest Regressor**  
  - Captures nonlinear interactions and feature importance.  
  - Tuned with grid search (`n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=2`).  
  - Achieved CV R² ≈ **0.58** for Points and ≈ **0.74** for PPP.  
  - More stable than Ridge, but less accurate than Gradient Boosting.

- **Gradient Boosting Regressor (GBR)**  
  - Tuned with grid search (`n_estimators=400`, `learning_rate=0.03`, `max_depth=4`, `subsample=0.7` for Points; shallower depth for PPP).  
  - Achieved CV R² ≈ **0.67 ± 0.10** for Points and ≈ **0.76 ± 0.08** for PPP.  
  - Consistently outperformed both Ridge and Random Forest, showing strong generalization to unseen games.  
  - Test‑set scatter plots (Actual vs Predicted) show tight clustering around the diagonal, especially for PPP.

**Summary of Findings:**  
- Gradient Boosting was the most effective model across both targets.  
- PPP proved more predictable than raw Points, likely because efficiency is less volatile than scoring volume.  
- Ridge regression was not viable, while Random Forest provided a reasonable but weaker alternative.  

  

---

### 3. Model Evaluation

I evaluated my models on the held‑out test set using three metrics:  
- **MAE** (Mean Absolute Error) – the average absolute difference between actual and predicted values.  
- **RMSE** (Root Mean Squared Error) – penalizes larger errors more strongly.  
- **R²** (Coefficient of Determination) – the proportion of variance explained by the model.  

#### Baseline Results (Before Improvements)

| Model             | Target | MAE   | RMSE  | R²    |
|-------------------|--------|-------|-------|-------|
| Linear Regression | PPP    | 0.164 | 0.207 | 0.103 |
| Random Forest     | PPP    | 0.161 | 0.210 | 0.071 |
| Linear Regression | Points | 5.360 | 6.757 | 0.385 |
| Random Forest     | Points | 5.621 | 7.307 | 0.281 |

I found that both models struggled to predict **PPP**, with R² values close to zero. For **Points**, Linear Regression explained about 38% of the variance, while Random Forest lagged at 28%. These weak results showed me that I needed better features and tuned ensemble methods.

---

#### Final Results (After Feature Engineering + Tuning)

| Model              | Target | MAE   | RMSE  | R²    |
|--------------------|--------|-------|-------|-------|
| Ridge              | PPP    | 0.103 | 0.125 | 0.682 |
| Gradient Boosting  | PPP    | 0.091 | 0.111 | 0.749 |
| Random Forest      | PPP    | 0.084 | 0.101 | **0.792** |
| XGBoost            | PPP    | 0.086 | 0.105 | 0.776 |
| Ridge              | Points | 3.270 | 4.072 | 0.752 |
| Gradient Boosting  | Points | 3.124 | 3.835 | **0.780** |
| Random Forest      | Points | 3.541 | 4.251 | 0.730 |
| XGBoost            | Points | 3.208 | 3.917 | 0.771 |

After adding contextual features (home/away, rest days, back‑to‑backs, game number), efficiency metrics (FG%, FT%, TS%, usage proxy), and rolling form features (3/5/10‑game averages and volatility), my models improved dramatically.  

I achieved R² ≈ 0.79 for PPP with Random Forest and R² ≈ 0.78 for Points with Gradient Boosting. XGBoost performed competitively across both targets. Ridge regression improved compared to the baseline but still lagged behind ensemble methods.  

Here you can see the comparisons in how the results got better through the tightness of the scatter plots. 
![PPP Actual vs Predicted](results/first_plots.png)  
![PPP Actual vs Predicted](results/all_plots.png)  

---
![PPP Actual vs Predicted](results/residual.png)  


## Residual Distribution Analysis

### PPP Models (Top Row)

- **PPP Ridge**  
  Wider spread, slight skew — suggests underfitting and more variance in errors.

- **PPP GBR (tuned)**  
  Tighter, more symmetric distribution — strong predictive power with low bias.

- **PPP RF (tuned)**  
  Similar to GBR — tight and centered, indicating robust performance.

- **PPP XGBoost**  
  Very tight and centered — excellent balance of accuracy and consistency.

### PTS Models (Bottom Row)

- **PTS Ridge**  
  Wider and flatter — more error variance, likely underfitting.

- **PTS GBR (tuned)**  
  Narrower and centered — best performer for Points.

- **PTS RF (tuned)**  
  Slightly wider than GBR — more variance, possibly overfitting.

- **PTS XGBoost**  
  Balanced and symmetric — competitive with GBR, but slightly more spread.


---

### What I Did
1. I cleaned the data and added context features like rest days, home/away, and game number.  
2. I also engineered efficiency metrics such as FG%, FT%, True Shooting %, and usage proxy.  
3. I created rolling averages and volatility measures over 3, 5, and 10 games to capture form.  
4. I tuned Random Forest and Gradient Boosting with GridSearchCV and added XGBoost for comparison.  
5. I evaluated all models with MAE, RMSE, and R², and visualized actual vs. predicted values and residual distributions.  

---

### Key Takeaway
I transformed weak baselines (R² ≈ 0.10 for PPP, 0.38 for Points) into strong ensemble models (R² ≈ 0.79 for PPP, 0.78 for Points). This before‑and‑after story demonstrates the impact of **feature engineering and model tuning** and shows my ability to deliver a full, reproducible ML workflow.


**Figures:**  
![PPP Actual vs Predicted](results/final.png) 



---

## How to Run

## Repository

This project is hosted on GitHub:  
[ML-Projects](https://github.com/wade-c03/ML-Projects.git)

To clone the repository:
```bash
git clone https://github.com/wade-c03/ML-Projects.git
cd ML-Projects

# How to Run This Notebook

## Install VS Code Extensions
Install the following extensions in **VS Code**:
- **Python** (for running Python code)
- **Jupyter** (for working with notebooks)

## Create and Activate a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows

Install Dependencies

pip install -r requirements.txt

## Open the Notebook

1. Open **VS Code**
2. Go to **File → Open Folder**
3. Select your project repository
4. Open: `notebooks/lebron_prediction.ipynb`

## Select the Python Interpreter

In the top-right of VS Code:
- Click the kernel / Python version selector
- Choose the interpreter from your `venv`

## Run the Notebook

- Use **Shift + Enter** or the ▶️ Run button to execute cells  
- `matplotlib` and `seaborn` plots will render inline in the notebook





ML-Projects/
│── notebooks/
│   └── lebron_prediction.ipynb   # Main workflow notebook
│── results/                      # Saved figures and plots
│── requirements.txt              # Dependencies
│── README.md                     # Project documentation




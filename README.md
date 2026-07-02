# Exam Score Prediction — Kaggle Playground

**Supervised regression pipeline** to predict student exam scores from behavioural, demographic, and environmental features.  
Kaggle Playground competition — 630k training samples, RMSE metric.



---

## Results

| Model / Step | Validation RMSE |
|---|---|
| Ridge (baseline) | 8.9093 |
| Random Forest | 9.1346 |
| LightGBM | 8.7732 |
| XGBoost | 8.7692 |
| Ensemble 50/50 (LightGBM + XGBoost) | 8.7572 |
| LightGBM + Target Encoding | 8.7590 |
| XGBoost + Target Encoding | 8.7513 |
| **Ensemble + Target Encoding (final)** | **8.7411** |
| **Kaggle public score** | **8.72525** |
| **Kaggle private score** | **8.75014** |

Local validation and Kaggle scores are consistent — no overfitting.

---

## Dataset

- **Train:** 630,000 student observations (80/20 split → 504k train / 126k val)
- **Test:** 270,000 observations for final submission
- **Target:** `exam_score` (continuous, 0–100)
- **Features:** 11 input variables — behavioural (`study_hours`, `class_attendance`), physiological (`sleep_hours`, `sleep_quality`), environmental (`facility_rating`, `internet_access`), and demographic (`age`, `gender`, `course`, `study_method`, `exam_difficulty`)

---

## Pipeline

### 1. Exploratory Data Analysis
- Pearson correlations reveal `study_hours` (r=0.76) and `class_attendance` (r=0.36) as the dominant predictors
- Low multicollinearity across features — all variables retained
- Ordinal variables (`sleep_quality`, `facility_rating`) show clear monotone progression with target; nominal variables (`gender`, `course`) show near-zero discriminative power in raw form

### 2. Preprocessing
- **Strict train/val split before any preprocessing** — all encoders and scalers fit on train only
- **Ordinal encoding** for `exam_difficulty`, `sleep_quality`, `facility_rating`, `internet_access` — order preserved (poor < average < good)
- **One-Hot Encoding** for `gender`, `course`, `study_method` — no artificial order imposed
- **Z-score standardisation** on numeric columns only (ordinal/OHE columns already on bounded scales)

### 3. Feature Selection
Random Forest trained on 50k samples to estimate feature importances — features below threshold 0.005 dropped (all `gender` and `course` OHE columns). Reduces noise for tree-based models.

### 4. Models
Iterative complexity progression:
- **Ridge** — linear baseline, captures the near-linear `study_hours` → `exam_score` relationship (RMSE 8.91)
- **LightGBM** — leaf-wise growth with early stopping; captures non-linearities Ridge misses (RMSE 8.77)
- **XGBoost** — level-wise growth with L1/L2 regularisation, histogram mode (RMSE 8.77)
- **Ensemble** — weighted average of LightGBM + XGBoost predictions; best at equal weights 50/50

### 5. Residual Analysis
LightGBM residuals reveal two structural issues motivating Target Encoding:
- **Heteroscedasticity** — errors increase for high predicted scores (80–100)
- **Ceiling effect** — model struggles to discriminate among top-performing students

### 6. Bayesian Target Encoding
Replaces categorical modalities with their smoothed mean `exam_score`:

$$\hat{\mu}_k = \frac{n_k \cdot \bar{y}_k + \lambda \cdot \bar{y}_{\text{global}}}{n_k + \lambda}, \quad \lambda = 10$$

- **5-fold CV anti-leakage** on train: each observation's encoding is computed from the 4 other folds only
- Applied to all 7 categorical variables; TE features concatenated alongside existing OHE/ordinal features
- Final predictions clipped to [0, 100]

---

## Repository Structure

```
kaggle-exam-score-prediction/
├── projet_kaggle_final.ipynb   # Full pipeline notebook
├── requirements.txt
└── README.md
```

> **Data:** available on [Kaggle](https://www.kaggle.com/competitions/playground-series-s4e10). 

---

## Stack

**Language:** Python  
**Libraries:** `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `matplotlib`  
**Methods:** Ridge, Random Forest, LightGBM (early stopping), XGBoost (histogram mode), model ensembling, Bayesian target encoding (5-fold CV), feature importance selection

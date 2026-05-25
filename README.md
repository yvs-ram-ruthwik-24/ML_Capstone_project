# Sports Score Prediction Using Custom NumPy Regression Models

This project is a Machine Learning capstone focused on predicting a player's performance score using custom regression models implemented from scratch with NumPy.

## Project Overview

The workflow includes:

- data preprocessing
- correlation-based feature reduction
- train-test splitting
- feature standardization
- custom model implementation
- performance evaluation
- model comparison
- a simple deployment demo

## Files

- `Capstone_p.py`: main training, evaluation, and comparison pipeline
- `deployment_demo.py`: simple terminal-based prediction demo
- `EPL_Soccer_MLR_LR.csv`: dataset used for the project
- `Final_Analytical_Report_.pdf`: final analytical report

## Models Implemented

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor

## Evaluation Metrics

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

## Final Results

| Model  | MSE      | RMSE     | R2       |
|--------|----------|----------|----------|
| Tree   | 1.981879 | 1.407792 | 0.943707 |
| Linear | 2.316157 | 1.521892 | 0.934212 |
| Lasso  | 2.316243 | 1.521921 | 0.934209 |
| Ridge  | 2.323125 | 1.524180 | 0.934014 |

The Decision Tree Regressor achieved the best performance on this dataset.

## How To Run

Run the training pipeline:

```powershell
py -3.12 Capstone_p.py
```

Run the deployment demo:

```powershell
py -3.12 deployment_demo.py
```

## Tech Stack

- Python
- NumPy
- Pandas
- VS Code


import numpy as np
import pandas as pd
from pathlib import Path

from Capstone_p import DecisionTree, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE, CORRELATION_THRESHOLD


FEATURE_ORDER = [
    "DistanceCovered(InKms)",
    "Goals",
    "AgentCharges",
    "BMI",
    "Cost",
    "PreviousClubCost",
]


def prepare_training_artifacts(
    csv_path,
    target_col=TARGET_COLUMN,
    corr_threshold=CORRELATION_THRESHOLD,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
):
    df = pd.read_csv(csv_path).dropna().copy()
    df = df.select_dtypes(include=[np.number])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    rng = np.random.default_rng(random_state)
    indices = np.arange(len(X))
    rng.shuffle(indices)
    split_idx = int(len(indices) * (1 - test_size))

    train_idx = indices[:split_idx]
    X_train = X.iloc[train_idx].copy()
    y_train = y.iloc[train_idx].to_numpy(dtype=float)

    corr = X_train.corr().abs()
    upper_triangle = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_cols = [col for col in upper_triangle.columns if any(upper_triangle[col] > corr_threshold)]

    X_train = X_train.drop(columns=drop_cols)
    train_mean = X_train.mean()
    train_std = X_train.std().replace(0, 1)
    X_train_scaled = ((X_train - train_mean) / train_std).fillna(0.0)

    return {
        "X_train": X_train_scaled.to_numpy(dtype=float),
        "y_train": y_train,
        "selected_features": X_train.columns.tolist(),
        "train_mean": train_mean,
        "train_std": train_std,
        "dropped_correlated_features": drop_cols,
    }


def collect_user_input(feature_names):
    print("\nEnter player details to predict Score:")
    values = {}

    for feature in feature_names:
        while True:
            try:
                values[feature] = float(input(f"{feature}: ").strip())
                break
            except ValueError:
                print("Please enter a valid numeric value.")

    return values


def build_input_row(user_values, feature_names, train_mean, train_std):
    raw_row = pd.DataFrame([user_values], columns=feature_names)
    scaled_row = ((raw_row - train_mean[feature_names]) / train_std[feature_names]).fillna(0.0)
    return scaled_row.to_numpy(dtype=float)


def main():
    csv_path = Path(__file__).with_name("EPL_Soccer_MLR_LR.csv")
    artifacts = prepare_training_artifacts(csv_path)

    model = DecisionTree(max_depth=4, min_samples_split=5)
    model.fit(artifacts["X_train"], artifacts["y_train"])

    print("Deployment Demo: Sports Score Prediction")
    print(f"Model used: Decision Tree")
    print(f"Selected features: {artifacts['selected_features']}")
    print(f"Dropped correlated features: {artifacts['dropped_correlated_features']}")

    user_values = collect_user_input(artifacts["selected_features"])
    input_row = build_input_row(
        user_values,
        artifacts["selected_features"],
        artifacts["train_mean"],
        artifacts["train_std"],
    )

    prediction = model.predict(input_row)[0]
    print(f"\nPredicted Score: {prediction:.4f}")


if __name__ == "__main__":
    main()

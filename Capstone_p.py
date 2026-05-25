import numpy as np
import pandas as pd
from pathlib import Path


TARGET_COLUMN = "Score"
TEST_SIZE = 0.2
RANDOM_STATE = 42
CORRELATION_THRESHOLD = 0.8


# =========================
# DATA PREPROCESSING
# =========================
def train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    indices = np.arange(len(X))
    rng.shuffle(indices)

    split_idx = int(len(indices) * (1 - test_size))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    return (
        X.iloc[train_idx].copy(),
        X.iloc[test_idx].copy(),
        y.iloc[train_idx].copy(),
        y.iloc[test_idx].copy(),
    )


def preprocess(
    csv_path,
    target_col=TARGET_COLUMN,
    corr_threshold=CORRELATION_THRESHOLD,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
):
    df = pd.read_csv(csv_path).dropna().copy()
    df = df.select_dtypes(include=[np.number])

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found in the numeric dataset.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Correlation filtering is learned from the training split only.
    corr = X_train.corr().abs()
    upper_triangle = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_cols = [col for col in upper_triangle.columns if any(upper_triangle[col] > corr_threshold)]

    X_train = X_train.drop(columns=drop_cols)
    X_test = X_test.drop(columns=drop_cols)

    # Standardization uses only training statistics to avoid leakage.
    train_mean = X_train.mean()
    train_std = X_train.std().replace(0, 1)

    X_train = ((X_train - train_mean) / train_std).fillna(0.0)
    X_test = ((X_test - train_mean) / train_std).fillna(0.0)

    return {
        "X_train": X_train.to_numpy(dtype=float),
        "X_test": X_test.to_numpy(dtype=float),
        "y_train": y_train.to_numpy(dtype=float),
        "y_test": y_test.to_numpy(dtype=float),
        "all_numeric_columns": df.columns.tolist(),
        "selected_features": X_train.columns.tolist(),
        "dropped_correlated_features": drop_cols,
        "target_column": target_col,
        "n_rows": len(df),
    }


# =========================
# METRICS
# =========================
def mse(y, y_pred):
    return float(np.mean((y - y_pred) ** 2))


def rmse(y, y_pred):
    return float(np.sqrt(mse(y, y_pred)))


def r2(y, y_pred):
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return float(1 - (ss_res / ss_tot))


# =========================
# MODELS
# =========================
class LinearRegression:
    def __init__(self, lr=0.01, n_iter=5000):
        self.lr = lr
        self.n_iter = n_iter
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.w = np.zeros(X.shape[1], dtype=float)
        self.b = 0.0
        n_samples = len(y)

        for _ in range(self.n_iter):
            y_pred = self.predict(X)
            error = y_pred - y

            dw = (X.T @ error) / n_samples
            db = np.sum(error) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b


class RidgeRegression:
    def __init__(self, alpha=0.1, lr=0.01, n_iter=5000):
        self.alpha = alpha
        self.lr = lr
        self.n_iter = n_iter
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.w = np.zeros(X.shape[1], dtype=float)
        self.b = 0.0
        n_samples = len(y)

        for _ in range(self.n_iter):
            y_pred = self.predict(X)
            error = y_pred - y

            dw = ((X.T @ error) + (self.alpha * self.w)) / n_samples
            db = np.sum(error) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b


class LassoRegression:
    def __init__(self, alpha=0.05, lr=0.01, n_iter=5000):
        self.alpha = alpha
        self.lr = lr
        self.n_iter = n_iter
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.w = np.zeros(X.shape[1], dtype=float)
        self.b = 0.0
        n_samples = len(y)

        for _ in range(self.n_iter):
            y_pred = self.predict(X)
            error = y_pred - y

            dw = ((X.T @ error) + (self.alpha * np.sign(self.w))) / n_samples
            db = np.sum(error) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b


# =========================
# BASIC DECISION TREE REGRESSOR
# =========================
class DecisionTree:
    def __init__(self, max_depth=4, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.tree = self._grow_tree(X, y, depth=0)
        return self

    def _grow_tree(self, X, y, depth):
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or np.allclose(y, y[0])
        ):
            return float(np.mean(y))

        best_feature = None
        best_val = None
        best_loss = float("inf")

        for feature_idx in range(X.shape[1]):
            feature_values = np.unique(X[:, feature_idx])

            if len(feature_values) < 2:
                continue

            thresholds = (feature_values[:-1] + feature_values[1:]) / 2.0

            for threshold in thresholds:
                left_mask = X[:, feature_idx] < threshold
                right_mask = ~left_mask

                left_y = y[left_mask]
                right_y = y[right_mask]

                if len(left_y) == 0 or len(right_y) == 0:
                    continue

                loss = (np.var(left_y) * len(left_y)) + (np.var(right_y) * len(right_y))

                if loss < best_loss:
                    best_feature = feature_idx
                    best_val = float(threshold)
                    best_loss = loss

        if best_feature is None:
            return float(np.mean(y))

        left_mask = X[:, best_feature] < best_val
        right_mask = ~left_mask

        return {
            "f": best_feature,
            "v": best_val,
            "left": self._grow_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._grow_tree(X[right_mask], y[right_mask], depth + 1),
        }

    def _predict_one(self, row, node):
        if not isinstance(node, dict):
            return node

        if row[node["f"]] < node["v"]:
            return self._predict_one(row, node["left"])

        return self._predict_one(row, node["right"])

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.tree) for row in X], dtype=float)


# =========================
# MAIN PIPELINE
# =========================
def run_all_models(csv_path):
    data = preprocess(csv_path)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    models = {
        "Linear": LinearRegression(lr=0.01, n_iter=5000),
        "Ridge": RidgeRegression(alpha=0.1, lr=0.01, n_iter=5000),
        "Lasso": LassoRegression(alpha=0.05, lr=0.01, n_iter=5000),
        "Tree": DecisionTree(max_depth=4, min_samples_split=5),
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        results.append(
            {
                "Model": name,
                "MSE": mse(y_test, preds),
                "RMSE": rmse(y_test, preds),
                "R2": r2(y_test, preds),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="RMSE").reset_index(drop=True)

    print("\nCapstone Project: Sports Score Prediction Using Custom NumPy Models")
    print(f"Dataset rows used: {data['n_rows']}")
    print(f"Target column: {data['target_column']}")
    print(f"Selected numeric features: {data['selected_features']}")
    print(f"Dropped correlated features: {data['dropped_correlated_features']}")
    print("\nModel Comparison")
    print(results_df.to_string(index=False))

    best_model = results_df.iloc[0]
    print(
        f"\nBest model based on RMSE: {best_model['Model']} "
        f"(RMSE={best_model['RMSE']:.4f}, R2={best_model['R2']:.4f})"
    )

    return results_df, data


# =========================
# RUN
# =========================
if __name__ == "__main__":
    csv_path = Path(__file__).with_name("EPL_Soccer_MLR_LR.csv")
    run_all_models(csv_path)

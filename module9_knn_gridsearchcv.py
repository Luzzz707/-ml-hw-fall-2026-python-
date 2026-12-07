"""Select a kNN classifier's k value with cross-validated grid search.

The program reads one-dimensional (x, y) training and test pairs, uses
NumPy arrays for the data, and reports the best k and held-out test accuracy.
"""

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


def read_positive_int(prompt: str) -> int:
    """Read a positive integer, repeating the prompt until input is valid."""
    while True:
        try:
            value = int(input(prompt))
        except ValueError:
            print("Please enter a whole number greater than zero.")
            continue
        if value > 0:
            return value
        print("Please enter a whole number greater than zero.")


def read_pair(x_prompt: str, y_prompt: str) -> tuple[float, int]:
    """Read one finite real feature and one non-negative integer label."""
    while True:
        try:
            x_value = float(input(x_prompt))
        except ValueError:
            print("X must be a real number.")
            continue
        if not np.isfinite(x_value):
            print("X must be finite.")
            continue

        try:
            raw_y = input(y_prompt).strip()
            if not raw_y.isdecimal():
                raise ValueError
            y_value = int(raw_y)
        except ValueError:
            print("Y must be a non-negative integer.")
            continue
        if y_value < 0:
            print("Y must be a non-negative integer.")
            continue
        return x_value, y_value


def read_dataset(size: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read size (x, y) pairs into NumPy feature and label arrays."""
    features = np.empty((size, 1), dtype=float)
    labels = np.empty(size, dtype=int)
    print(f"Enter the {name} pairs:")
    for index in range(size):
        print(f"Pair {index + 1} of {size}")
        features[index, 0], labels[index] = read_pair(
            "  X (real number): ", "  Y (non-negative integer): "
        )
    return features, labels


def make_cv(labels: np.ndarray):
    """Use stratified folds when possible, otherwise ordinary shuffled folds."""
    _, class_counts = np.unique(labels, return_counts=True)
    n_splits = min(5, len(labels))
    if class_counts.min() >= 2:
        n_splits = min(n_splits, int(class_counts.min()))
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def main() -> None:
    print("kNN Classifier with GridSearchCV")

    n_train = read_positive_int("Enter the number of training pairs N: ")
    X_train, y_train = read_dataset(n_train, "training")

    n_test = read_positive_int("Enter the number of test pairs M: ")
    X_test, y_test = read_dataset(n_test, "test")

    # Cross-validation needs at least two training examples. The candidate k
    # values must also fit within the smallest cross-validation training fold.
    if n_train < 2:
        raise ValueError(
            "At least two training pairs are required for cross-validated search."
        )
    cv = make_cv(y_train)
    n_splits = cv.get_n_splits(X_train, y_train)
    smallest_fold_train_size = n_train - int(np.ceil(n_train / n_splits))
    max_k = min(10, smallest_fold_train_size)
    if max_k < 1:
        raise ValueError("Not enough training pairs for cross-validated k search.")

    search = GridSearchCV(
        estimator=KNeighborsClassifier(),
        param_grid={"n_neighbors": list(range(1, max_k + 1))},
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    test_accuracy = best_model.score(X_test, y_test)

    print(f"Best k: {search.best_params_['n_neighbors']}")
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()

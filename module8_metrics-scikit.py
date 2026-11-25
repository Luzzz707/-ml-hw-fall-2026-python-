"""Interactive precision and recall calculator using NumPy and Scikit-learn."""

import numpy as np
from sklearn.metrics import precision_score, recall_score


def read_positive_integer(prompt: str) -> int:
    """Read an integer greater than zero, retrying until valid input is given."""
    while True:
        try:
            value = int(input(prompt))
        except ValueError:
            print("Please enter a positive integer.")
            continue

        if value > 0:
            return value
        print("Please enter a positive integer.")


def read_binary_label(prompt: str) -> int:
    """Read a class label that is either 0 or 1."""
    while True:
        try:
            value = int(input(prompt))
        except ValueError:
            print("Please enter 0 or 1.")
            continue

        if value in (0, 1):
            return value
        print("Please enter 0 or 1.")


def main() -> None:
    n = read_positive_integer("Enter N (number of points, a positive integer): ")

    # Each row stores [ground_truth_label, predicted_label].
    points = np.empty((n, 2), dtype=int)
    for index in range(n):
        print(f"Enter point {index + 1}:")
        points[index, 0] = read_binary_label("  Ground truth X (0 or 1) = ")
        points[index, 1] = read_binary_label("  Predicted class Y (0 or 1) = ")

    y_true = points[:, 0]
    y_pred = points[:, 1]

    # By convention, class 1 is treated as the positive class.
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")


if __name__ == "__main__":
    main()

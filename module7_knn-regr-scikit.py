"""Interactive k-NN regression using NumPy and Scikit-learn."""

import numpy as np
from sklearn.neighbors import KNeighborsRegressor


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


def read_real_number(prompt: str) -> float:
    """Read a finite real number, retrying until valid input is given."""
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("Please enter a real number.")
            continue

        if np.isfinite(value):
            return value
        print("Please enter a finite real number.")


def main() -> None:
    n = read_positive_integer("Enter N (number of points, a positive integer): ")
    k = read_positive_integer("Enter k (number of neighbors, a positive integer): ")

    # Each row stores one point as [x, y]. NumPy manages the input data.
    points = np.empty((n, 2), dtype=float)
    for index in range(n):
        print(f"Enter point {index + 1}:")
        points[index, 0] = read_real_number("  x = ")
        points[index, 1] = read_real_number("  y = ")

    # The labels are the y-coordinates; NumPy computes their population variance.
    labels = points[:, 1]
    print(f"Variance of training labels: {np.var(labels)}")

    query_x = read_real_number("Enter the input X: ")

    if k > n:
        print(f"Error: k ({k}) cannot be greater than N ({n}).")
        return

    # Scikit-learn expects X to have shape (number of examples, number of features).
    input_features = points[:, 0].reshape(-1, 1)
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(input_features, labels)

    predicted_y = model.predict(np.array([[query_x]]))[0]
    print(f"Predicted Y: {predicted_y}")


if __name__ == "__main__":
    main()

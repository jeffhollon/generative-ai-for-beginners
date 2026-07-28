"""LOWESS (Locally Weighted Scatterplot Smoothing) implementation.

Fits a smooth curve through noisy (x, y) data by running a weighted
local linear regression around each point, where nearby points are
weighted more heavily than distant ones (tricube kernel).
"""

import numpy as np


def lowess(x, y, frac=0.3, iterations=3):
    """Smooth (x, y) data using LOWESS.

    Args:
        x: 1D array-like of predictor values.
        y: 1D array-like of response values, same length as x.
        frac: Fraction of points used for each local regression (0, 1].
        iterations: Number of robustifying iterations that down-weight
            outliers based on residuals.

    Returns:
        1D numpy array of fitted values, one per input point, ordered
        to match the input x/y (not sorted).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    k = max(int(np.ceil(frac * n)), 2)

    robust_weights = np.ones(n)
    fitted = np.zeros(n)

    for _ in range(iterations):
        for i in range(n):
            distances = np.abs(x - x[i])
            neighbors = np.argsort(distances)[:k]
            max_dist = distances[neighbors].max()

            if max_dist == 0:
                tricube = np.ones(k)
            else:
                scaled = np.clip(distances[neighbors] / max_dist, 0, 1)
                tricube = (1 - scaled ** 3) ** 3

            weights = tricube * robust_weights[neighbors]

            x_nb = x[neighbors]
            y_nb = y[neighbors]

            # Weighted linear regression: y = a + b*x
            w_sum = weights.sum()
            x_mean = np.sum(weights * x_nb) / w_sum
            y_mean = np.sum(weights * y_nb) / w_sum
            x_centered = x_nb - x_mean
            y_centered = y_nb - y_mean

            denom = np.sum(weights * x_centered ** 2)
            if denom == 0:
                slope = 0.0
            else:
                slope = np.sum(weights * x_centered * y_centered) / denom
            intercept = y_mean - slope * x_mean

            fitted[i] = intercept + slope * x[i]

        # Update robustness weights using bisquare function on residuals.
        residuals = y - fitted
        s = np.median(np.abs(residuals))
        if s == 0:
            break
        scaled_residuals = np.clip(residuals / (6 * s), -1, 1)
        robust_weights = (1 - scaled_residuals ** 2) ** 2

    return fitted


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    x = np.linspace(0, 4 * np.pi, 200)
    y = np.sin(x) + rng.normal(scale=0.3, size=x.shape)

    smoothed = lowess(x, y, frac=0.2, iterations=3)

    plt.scatter(x, y, s=10, alpha=0.5, label="noisy data")
    plt.plot(x, smoothed, color="red", linewidth=2, label="LOWESS fit")
    plt.legend()
    plt.title("LOWESS Smoothing Example")
    plt.savefig("lowess_example.png")
    print("Saved plot to lowess_example.png")

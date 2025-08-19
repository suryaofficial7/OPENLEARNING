import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)  # y = 4 + 3X + noise

# Linear regression using Normal Equation: θ = (X^T * X)^-1 * X^T * y
X_b = np.c_[np.ones((100, 1)), X]  # Add bias (1s)
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

print("Best parameters (intercept, slope):", theta_best.ravel())

# Predictions
X_new = np.array([[0], [2]])
X_new_b = np.c_[np.ones((2, 1)), X_new]
y_predict = X_new_b.dot(theta_best)

# Plot
plt.scatter(X, y, alpha=0.6, label="Data points")
plt.plot(X_new, y_predict, "r-", label="Best Fit Line")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

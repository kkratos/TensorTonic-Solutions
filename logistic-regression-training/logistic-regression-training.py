import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    
    n_samples, n_features = X.shape
    
    # 1. Initialize weights and bias to zeros
    w = np.zeros(n_features)
    b = 0.0

    # 2. Gradient descent loop
    for _ in range(steps):
        # Forward pass: z = Xw + b
        z = np.dot(X, w) + b
        y_pred = _sigmoid(z)
        
        # Compute gradients relative to binary cross-entropy loss
        dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
        db = (1 / n_samples) * np.sum(y_pred - y)
        
        # Update parameters
        w -= lr * dw
        b -= lr * db
        
    return w, b
# import libraries
import numpy as np  # for numerical operations
import pandas as pd  # for data manipulation
import matplotlib.pyplot as plt  # for data visualization

# load data
data = pd.read_csv("digit-recognizer-data/train.csv")

data = np.array(data)  # convert data to numpy array

m, n = data.shape  # get the number of rows and columns
np.random.shuffle(data)  # shuffle the data

# split the data into validation and training sets
val = data[0:1000].T
train = data[1000:m].T

# split the validation data into features and labels
y_val = val[0]
X_val = val[1:n]
X_val = X_val / 255.0

# split the training data into features and labels
y_train = train[0]
X_train = train[1:n]
X_train = X_train / 255.0
_, m_train = X_train.shape


def init_params():
    """
    Initialize the parameters for the neural network using He initialization.
    """
    W1 = np.random.randn(10, 784) * np.sqrt(2.0 / 784)
    b1 = np.zeros((10, 1))
    W2 = np.random.randn(10, 10) * np.sqrt(2.0 / 10)
    b2 = np.zeros((10, 1))
    return W1, b1, W2, b2


def ReLU(Z):
    """
    Apply the ReLU activation function.
    """
    return np.maximum(Z, 0)


def softmax(Z):
    """
    Apply the softmax activation function with numerical stability.
    """
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def forward_prop(W1, b1, W2, b2, X):
    """
    Perform forward propagation.
    """
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


def one_hot(Y):
    """
    Convert the labels to one-hot encoding.
    """
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y


def deriv_ReLU(Z):
    """
    Compute the derivative of the ReLU activation function.
    """
    return Z > 0


def back_prop(Z1, A1, Z2, A2, W1, W2, X, Y, one_hot_Y):
    """
    Perform backpropagation.
    """
    m_batch = X.shape[1]
    dZ2 = A2 - one_hot_Y
    dW2 = (1 / m_batch) * dZ2.dot(A1.T)
    db2 = (1 / m_batch) * np.sum(dZ2, axis=1, keepdims=True)
    dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1)
    dW1 = (1 / m_batch) * dZ1.dot(X.T)
    db1 = (1 / m_batch) * np.sum(dZ1, axis=1, keepdims=True)
    return dW1, db1, dW2, db2


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    """
    Update the parameters using gradient descent.
    """
    W1 -= alpha * dW1
    b1 -= alpha * db1
    W2 -= alpha * dW2
    b2 -= alpha * db2
    return W1, b1, W2, b2


def get_predictions(A2):
    """
    Get the predictions from the output layer.
    """
    return np.argmax(A2, axis=0)


def get_accuracy(predictions, Y):
    """
    Compute the accuracy of the model.
    """
    return np.sum(predictions == Y) / Y.size


def gradient_descent(X, Y, alpha, iterations):
    """
    Perform gradient descent.
    """
    W1, b1, W2, b2 = init_params()
    one_hot_Y = one_hot(Y)  # Pre-compute one-hot encoding

    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, W1, W2, X, Y, one_hot_Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        if i % 10 == 0:
            print(f"Iteration: {i}")
            predictions = get_predictions(A2)
            accuracy = get_accuracy(predictions, Y)
            print(f"Accuracy: {accuracy:.4f}")
    return W1, b1, W2, b2


# Train the model
W1, b1, W2, b2 = gradient_descent(X_train, y_train, 0.10, 500)

# Test the model
Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X_val)
predictions = get_predictions(A2)
print(f"Validation Accuracy: {get_accuracy(predictions, y_val):.4f}")

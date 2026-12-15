import numpy as np

x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def loss_fn(p, y):
    return -np.mean(y*np.log(p + 1e-9) + (1-y)*np.log(1-p + 1e-9))

def init_params(input_size, hidden_size, output_size):
    np.random.seed(42)
    W1 = np.random.randn(input_size, hidden_size) * 0.01
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, output_size) * 0.01
    b2 = np.zeros((1, output_size))
    return W1, b1, W2, b2

def forward_pass(X, W1, b1, W2, b2):
    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)
    return Z1, A1, Z2, A2

def backward_pass(X, y, Z1, A1, Z2, A2, W2):
    m = X.shape[0]
    dZ2 = A2 - y
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * A1 * (1 - A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    return W1, b1, W2, b2

def train(X, y, hidden_size=2, learning_rate=0.1, num_iterations=10000):
    input_size = X.shape[1]
    output_size = y.shape[1]
    W1, b1, W2, b2 = init_params(input_size, hidden_size, output_size)

    for i in range(num_iterations):
        Z1, A1, Z2, A2 = forward_pass(X, W1, b1, W2, b2)
        loss = loss_fn(A2, y)
        dW1, db1, dW2, db2 = backward_pass(X, y, Z1, A1, Z2, A2, W2)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate)

        if i % 1000 == 0:
            print(f"Iteration {i}, Loss: {loss}")

    return W1, b1, W2, b2

if __name__ == "__main__":
    W1, b1, W2, b2 = train(x, y)

    # Test the trained model
    _, _, _, A2 = forward_pass(x, W1, b1, W2, b2)
    predictions = (A2 > 0.5).astype(int)
    print("Predictions:")
    print(predictions)
    
    # Test the model on the training data
    accuracy = np.mean(predictions == y)
    print(f"Training Accuracy: {accuracy * 100:.2f}%")
    
    
    #Test on an example input
    test_input = np.array([[1, 0]])
    _, _, _, test_output = forward_pass(test_input, W1, b1, W2, b2)
    test_prediction = (test_output > 0.5).astype(int)
    print(f"Test Input: {test_input}, Prediction: {test_prediction}")
    
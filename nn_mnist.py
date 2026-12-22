import numpy as np

def read_mnist_images(filename):
    with open(filename, 'rb') as f:
        f.read(16)
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8)
        images = data.reshape(-1, 28*28)
        return images / 255.0 
    
def read_mnist_labels(filename):
    with open(filename, 'rb') as f:
        f.read(8)
        buf = f.read()
        labels = np.frombuffer(buf, dtype=np.uint8)
        return labels
    
def load_mnist_data():
    train_images = read_mnist_images('mnist/train-images.idx3-ubyte')
    train_labels = read_mnist_labels('mnist/train-labels.idx1-ubyte')
    test_images = read_mnist_images('mnist/t10k-images.idx3-ubyte')
    test_labels = read_mnist_labels('mnist/t10k-labels.idx1-ubyte')
    
    return (train_images, train_labels), (test_images, test_labels)

def one_hot_encode(labels, num_classes=10):
    one_hot = np.zeros((labels.size, num_classes))
    one_hot[np.arange(labels.size), labels] = 1
    return one_hot

#Functions and cross entropy loss
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def cross_entropy_loss(y_true, y_pred):
    m = y_true.shape[0]
    p = softmax(y_pred)
    log_likelihood = -np.log(p[range(m), y_true])
    loss = np.sum(log_likelihood) / m
    return loss

def relu(x):
    return np.maximum(0, x)

def init_parameters(input_size, hidden_size, output_size):
    np.random.seed(42)
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
    b2 = np.zeros((1, output_size))
    return W1, b1, W2, b2

def forward_pass(X, W1, b1, W2, b2):
    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)
    Z2 = np.dot(A1, W2) + b2
    return Z1, A1, Z2

def backward_pass(X, y_true, Z1, A1, Z2, W2):
    m = X.shape[0]
    p = softmax(Z2)
    p[range(m), y_true] -= 1
    dZ2 = p / m
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * (Z1 > 0)
    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

def update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    return W1, b1, W2, b2

def train(X, y, hidden_size=128, learning_rate=0.1, epochs=10, batch_size=64):
    input_size = X.shape[1]
    output_size = 10  # Number of classes for MNIST
    W1, b1, W2, b2 = init_parameters(input_size, hidden_size, output_size)
    m = X.shape[0]

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        for start in range(0, m, batch_size):
            batch_indices = indices[start:start + batch_size]
            X_batch = X[batch_indices]
            y_batch = y[batch_indices]

            Z1, A1, Z2 = forward_pass(X_batch, W1, b1, W2, b2)
            dW1, db1, dW2, db2 = backward_pass(X_batch, y_batch, Z1, A1, Z2, W2)
            W1, b1, W2, b2 = update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate)

        _, _, Z2_full = forward_pass(X, W1, b1, W2, b2)
        loss = cross_entropy_loss(y, Z2_full)
        train_accuracy = evaluate(X, y, W1, b1, W2, b2)
        print(f"Epoch {epoch + 1}/{epochs}  Loss: {loss:.4f}  Train accuracy: {train_accuracy * 100:.2f}%")

    return W1, b1, W2, b2

def predict(X, W1, b1, W2, b2):
    _, _, Z2 = forward_pass(X, W1, b1, W2, b2)
    predictions = np.argmax(softmax(Z2), axis=1)
    return predictions

def evaluate(X, y, W1, b1, W2, b2):
    predictions = predict(X, W1, b1, W2, b2)
    accuracy = np.mean(predictions == y)
    return accuracy

if __name__ == "__main__":
    (train_images, train_labels), (test_images, test_labels) = load_mnist_data()
    
    W1, b1, W2, b2 = train(train_images, train_labels, hidden_size=128, learning_rate=0.1, epochs=10)
    
    train_accuracy = evaluate(train_images, train_labels, W1, b1, W2, b2)
    test_accuracy = evaluate(test_images, test_labels, W1, b1, W2, b2)
    
    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
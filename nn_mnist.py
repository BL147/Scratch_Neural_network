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



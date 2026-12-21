import numpy as np
import gzip

def read_mnist_images(mnist_images_filename):
    with gzip.open(mnist_images_filename, 'rb') as f:
        f.read(16)
        buf = f.read()
        data = np.frombuffer(buf, dtype=np.uint8)
        images = data.reshape(-1, 28*28)
        return images / 255.0 
    
def read_mnist_labels(mnist_labels_filename):
    with gzip.open(mnist_labels_filename, 'rb') as f:
        f.read(8)
        buf = f.read()
        labels = np.frombuffer(buf, dtype=np.uint8)
        return labels
    
def load_mnist_data():
    train_images = read_mnist_images('train-images-idx3-ubyte.gz')
    train_labels = read_mnist_labels('train-labels-idx1-ubyte.gz')
    test_images = read_mnist_images('t10k-images-idx3-ubyte.gz')
    test_labels = read_mnist_labels('t10k-labels-idx1-ubyte.gz')
    
    return (train_images, train_labels), (test_images, test_labels)


if __name__ == "__main__":
    (train_images, train_labels), (test_images, test_labels) = load_mnist_data()
    print("Training images shape:", train_images.shape)
    print("Training labels shape:", train_labels.shape)
    print("Test images shape:", test_images.shape)
    print("Test labels shape:", test_labels.shape)
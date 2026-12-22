# Scratch Neural Network

A neural network built from scratch in **NumPy only**: no PyTorch, TensorFlow or scikit-learn models. Forward pass, backpropagation and gradient descent are all written by hand.

I built it step by step, starting from regression and ending with a network that recognises handwritten digits.

## Results

| Project      | Model                          | Result                                                  |
| ------------ | ------------------------------ | ------------------------------------------------------- |
| XOR          | 2 → 4 → 1, sigmoid             | 100% accuracy (a single neuron cannot solve XOR)        |
| MNIST digits | 784 → 128 → 10, ReLU + softmax | **97.67% test accuracy** (98.70% train) after 10 epochs |

## Project structure

| File              | What it does                                                        |
| ----------------- | ------------------------------------------------------------------- |
| `linear_reg.py`   | Linear regression using the normal equation                         |
| `logistic_reg.py` | Logistic regression (a single neuron) trained with gradient descent |
| `test.py`         | Quick test of the logistic regression on a simple dataset           |
| `nn_xor.py`       | Two-layer neural network with backpropagation, learns XOR           |
| `nn_mnist.py`     | Neural network for MNIST with mini-batch training                   |

## How the MNIST network works

- **Architecture:** 784 inputs (28×28 pixels) → 128 hidden neurons (ReLU) → 10 outputs (softmax)
- **Loss:** categorical cross-entropy
- **Backprop:** output error is `softmax − one_hot`, passed back through `W2`, multiplied by the ReLU derivative
- **Training:** mini-batch gradient descent (batch size 64, learning rate 0.1, 10 epochs), data reshuffled every epoch
- **Pixels** are scaled to the 0 to 1 range before training

## Setup

```bash
git clone https://github.com/BL147/Scratch_Neural_network
cd Scratch_Neural_network
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib
```

### MNIST data

The data is not stored in this repo. Download the MNIST dataset in IDX format (for example the "MNIST Dataset" by hojjatk on Kaggle) and extract it so the folder looks like this:

```
mnist/
├── train-images.idx3-ubyte
├── train-labels.idx1-ubyte
├── t10k-images.idx3-ubyte
└── t10k-labels.idx1-ubyte
```

## Run

```bash
python nn_xor.py      # XOR, takes a second
python nn_mnist.py    # MNIST, prints loss and accuracy every epoch
```

Example MNIST output:

```
Epoch 1/10  Loss: 0.2392  Train accuracy: 93.04%
...
Epoch 10/10  Loss: 0.0488  Train accuracy: 98.70%
Training Accuracy: 98.70%
Test Accuracy: 97.67%
```

## What I learned

- Why weights must start as random values (zeros or tiny values leave the network stuck at a loss of ln 2 on XOR)
- Why full-batch training on 60,000 images is slow, and how mini-batches fix it
- How the chain rule turns into the backward pass, line by line
- How softmax with cross-entropy gives the clean gradient `A − Y`

## Next steps

- Gradient check for the MNIST network
- A reusable `NeuralNetwork` class with any number of layers
- Compare against the same model in PyTorch
- Convolutional network on Colab

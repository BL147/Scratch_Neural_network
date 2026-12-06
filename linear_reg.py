import numpy as np
import pandas as pd

class LinearRegression:
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        self.m = len(Y)
        self.theta = np.zeros(X.shape[1])
    
    def fit(self):
        X_transpose = np.transpose(self.X)
        self.theta = np.linalg.inv(X_transpose.dot(self.X)).dot(X_transpose).dot(self.Y)
    
    def predict(self, X_new):
        return X_new.dot(self.theta)
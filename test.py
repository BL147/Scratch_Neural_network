import sklearn.datasets as datasets
import numpy as np
from sklearn.model_selection import train_test_split
import logistic_reg as lr

def test_logistic_regression():
    X, y = datasets.make_blobs(n_samples=1000, centers=2, n_features=2, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = lr.logistic_reg(learning_rate=0.1, num_iterations=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = np.mean(predictions == y_test)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    test_logistic_regression()
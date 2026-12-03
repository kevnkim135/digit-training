"""Evaluates the saved MNIST weights (weights.json) on the full 10k test set.

Pure Python, read-only: it never retrains or overwrites weights.json.
Run from the repository root:  python3 src/evaluate_mnist.py
"""

import sys
import time

from deep_network import NeuralNetwork
from mnist_loader import load_images, load_labels


def main() -> None:
    min_accuracy = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0

    model = NeuralNetwork(in_dim=784, hid1_dim=128, hid2_dim=128, out_dim=10)
    model.load_weights("weights.json")
    X_test = load_images("data/t10k-images-idx3-ubyte")
    y_test = load_labels("data/t10k-labels-idx1-ubyte")

    start = time.time()
    correct = sum(model.predict(x) == y for x, y in zip(X_test, y_test))
    accuracy = 100.0 * correct / len(y_test)
    print(f"MNIST test accuracy: {correct}/{len(y_test)} = {accuracy:.2f}% ({time.time() - start:.1f}s)")

    if accuracy < min_accuracy:
        sys.exit(f"accuracy {accuracy:.2f}% is below the required {min_accuracy:.2f}%")


if __name__ == "__main__":
    main()

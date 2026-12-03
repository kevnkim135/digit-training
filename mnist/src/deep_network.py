import math
import random
import json


class NeuralNetwork:
    """
    A 3-layer Multi-Layer Perceptron (MLP) from scratch in pure Python
    Input (784) -> Linear 1 -> ReLU (128) -> Linear 2 -> ReLU (128) -> Linear 3 -> Softmax (10)"""


    def __init__(self, in_dim: int = 784, hid1_dim: int = 128, hid2_dim: int = 128, out_dim: int = 10, seed: int = 42):
        random.seed(seed)
        self.in_dim = in_dim
        self.hid1_dim = hid1_dim
        self.hid2_dim = hid2_dim
        self.out_dim = out_dim

        # WEIGHTS AND BIASES INITIALIZATION

        limit1 = math.sqrt(6.0/in_dim)
        limit2 = math.sqrt(6.0/hid1_dim)
        limit3 = math.sqrt(6.0/hid2_dim)

        self.W1: list[list[float]] = [
            [random.uniform(-limit1, limit1) for _ in range(hid1_dim)]
            for _ in range(in_dim)
        ]

        self.b1: list[float] = [0.0] * hid1_dim

        self.W2: list[list[float]] = [
            [random.uniform(-limit2,limit2) for _ in range(hid2_dim)]
            for _ in range(hid1_dim)
        ]

        self.b2: list[float] = [0.0] * hid2_dim

        self.W3: list[list[float]] = [
            [random.uniform(-limit3,limit3) for _ in range(out_dim)]
            for _ in range(hid2_dim)
        ]

        self.b3: list[float] = [0.0] * out_dim

        # CACHED ACTIVATIONS

        self.x: list[float] = []
        self.h1: list[float] = []
        self.h2: list[float] = []
        self.probs: list[float] = []

        # GRADIENT ACCUMULATOR BUFFERS

        self.dW1: list[list[float]] = [[0.0] * hid1_dim for _ in range(in_dim)]
        self.dW2: list[list[float]] = [[0.0] * hid2_dim for _ in range(hid1_dim)]
        self.dW3: list[list[float]] = [[0.0] * out_dim for _ in range(hid2_dim)]
        self.db1: list[float] = [0.0] * hid1_dim
        self.db2: list[float] = [0.0] * hid2_dim
        self.db3: list[float] = [0.0] * out_dim

    def zero_grad(self) -> None:
        """Resets gradient matrices to zero for next batch"""
        self.dW1 = [[0.0] * self.hid1_dim for _ in range(self.in_dim)]
        self.dW2 = [[0.0] * self.hid2_dim for _ in range(self.hid1_dim)]
        self.dW3 = [[0.0] * self.out_dim for _ in range(self.hid2_dim)]
        self.db1 = [0.0] * self.hid1_dim
        self.db2 = [0.0] * self.hid2_dim
        self.db3 = [0.0] * self.out_dim

    def forward(self, x: list[float]) -> list[float]:
        # Save input for backpropagation
        self.x = x

        # Hidden Layers + ReLU
        h1 = list(self.b1)

        for i in range(self.in_dim):
            xi = x[i]
            if xi == 0.0:
                continue
            w1_row = self.W1[i]
            for j1 in range(self.hid1_dim):
                h1[j1] += xi * w1_row[j1]

        # Apply ReLU activation: max(0.0, z1_j)
        self.h1 = [val if val > 0.0 else 0.0 for val in h1]

        h2 = list(self.b2)

        for j1 in range(self.hid1_dim):
            h1j1 = self.h1[j1]
            if h1j1 == 0.0:
                continue
            w2_row = self.W2[j1]
            for j2 in range(self.hid2_dim):
                h2[j2] += h1j1 * w2_row[j2]

        # Apply ReLU activation: max(0.0, z2_j)
        self.h2 = [val if val > 0.0 else 0.0 for val in h2]

        # Output Layer (Logits)
        z = list(self.b3)

        for j2 in range(self.hid2_dim):
            h2j2 = self.h2[j2]
            if h2j2 == 0.0:
                continue
            w3_row = self.W3[j2]
            for k in range(self.out_dim):
                z[k] += h2j2 * w3_row[k]

        # Softmax
        max_z = max(z)
        exps = [math.exp(zi - max_z) for zi in z]
        sum_exps = sum(exps)

        self.probs = [e / sum_exps for e in exps]
        return self.probs


    def compute_loss(self, probs: list[float], target_label: int) -> float:
        """
        Compute scalar Cross-Entropy Loss for a single prediction:
        L = -ln(probs[target_label] + 1e-10)
        """
        return -math.log(probs[target_label] + 1e-10)


    def backward(self, target_label: int) -> None:
        """
        Computes gradients for a single image (using cached self.x, self.h1, self.h2, self.probs
        and ACCUMULATES (+=) them into self.dW1, self.dW2, self.dW3, self.db1, self.db2, self.db3"""

        # dL/dz = y-hat - y (derivative of loss with respect to logits)
        dz3 = list(self.probs)
        dz3[target_label] -= 1.0

        for k in range(self.out_dim):
            self.db3[k] += dz3[k]

        dz2 = [0.0] * self.hid2_dim
        for j2 in range(self.hid2_dim):
            h2j2 = self.h2[j2]
            if h2j2 <= 0.0:
                continue
            dw3_row = self.dW3[j2]
            w3_row = self.W3[j2]
            grad_sum = 0.0
            
            for k in range(self.out_dim):
                dz3_k = dz3[k]
                dw3_row[k] += h2j2 * dz3_k
                grad_sum += w3_row[k] * dz3_k

            dz2[j2] = grad_sum
            self.db2[j2] += dz2[j2]

        dz1 = [0.0] * self.hid1_dim
        for j1 in range(self.hid1_dim):
            h1j1 = self.h1[j1]
            if h1j1 <= 0.0:
                continue
            dw2_row = self.dW2[j1]
            w2_row = self.W2[j1]
            grad_sum = 0.0

            for j2 in range(self.hid2_dim):
                dz2_j2 = dz2[j2]
                dw2_row[j2] += h1j1 * dz2_j2
                grad_sum += w2_row[j2] * dz2_j2

            dz1[j1] = grad_sum
            self.db1[j1] += dz1[j1]

        for i in range(self.in_dim):
            xi = self.x[i]
            if xi == 0.0:
                continue
            dw1_row = self.dW1[i]
            for j1 in range(self.hid1_dim):
                dw1_row[j1] += xi * dz1[j1]


    def step(self, lr: float, batch_size: int) -> None:
        """
        Applies one mini-batch gradient descent update to W1~3 and b1~3
        """
        scale = lr / batch_size
        for i in range(self.in_dim):
            w1_row = self.W1[i]
            dw1_row = self.dW1[i]
            for j1 in range(self.hid1_dim):
                dw = dw1_row[j1]
                if dw != 0.0:
                    w1_row[j1] -= scale * dw

        for j1 in range(self.hid1_dim):
            self.b1[j1] -= scale * self.db1[j1]
            w2_row = self.W2[j1]
            dw2_row = self.dW2[j1]
            for j2 in range(self.hid2_dim):
                w2_row[j2] -= scale * dw2_row[j2]

        for j2 in range(self.hid2_dim):
            self.b2[j2] -= scale * self.db2[j2]
            w3_row = self.W3[j2]
            dw3_row = self.dW3[j2]
            for k in range(self.out_dim):
                w3_row[k] -= scale * dw3_row[k]

        for k in range(self.out_dim):
            self.b3[k] -= scale * self.db3[k]

    def predict(self, x: list[float]) -> int:
        """Runs forward(x) and returns the integer index (0-9) with the highest probability"""
        probs = self.forward(x)
        return max(range(self.out_dim), key=probs.__getitem__)

    def save_weights(self, filepath: str = "weights.json") -> None:
        data = {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3
        }

        with open(filepath, "w") as f:
            json.dump(data, f)
        print(f"Saved trained weights to {filepath}")

    def load_weights(self, filepath: str = "weights.json"):
        with open(filepath, "rb") as f:
            data = json.load(f)
        self.W1, self.b1 = data["W1"], data["b1"]
        self.W2, self.b2 = data["W2"], data["b2"]
        self.W3, self.b3 = data["W3"], data["b3"]
        print(f"Loaded trained weights from {filepath}")


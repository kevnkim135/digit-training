import math
import random


class DigitNetwork:
    """
    A 2-layer Multi-Layer Perceptron (MLP) from scratch in pure Python:
    Input (784) -> Linear 1 -> ReLU (128) -> Linear 2 -> Softmax (10)
    """

    def __init__(self, in_dim: int = 784, hid_dim: int = 128, out_dim: int = 10, seed: int = 42):
        random.seed(seed)
        self.in_dim = in_dim
        self.hid_dim = hid_dim
        self.out_dim = out_dim

        # ------------------------------------------------------------------
        # 1. WEIGHTS & BIASES INITIALIZATION
        # ------------------------------------------------------------------
        limit1 = 1.0 / math.sqrt(in_dim)
        limit2 = 1.0 / math.sqrt(hid_dim)

        # Initialize directly using list comprehensions & list multiplication
        self.W1: list[list[float]] = [
            [random.uniform(-limit1, limit1) for _ in range(hid_dim)]
            for _ in range(in_dim)
        ]
        self.b1: list[float] = [0.0] * hid_dim

        self.W2: list[list[float]] = [
            [random.uniform(-limit2, limit2) for _ in range(out_dim)]
            for _ in range(hid_dim)
        ]
        self.b2: list[float] = [0.0] * out_dim

        # ------------------------------------------------------------------
        # 2. CACHED ACTIVATIONS (Saved during forward() for use in backward())
        # ------------------------------------------------------------------
        self.x: list[float] = []
        self.h: list[float] = []
        self.probs: list[float] = []

        # ------------------------------------------------------------------
        # 3. GRADIENT ACCUMULATOR BUFFERS (For Mini-Batching)
        # ------------------------------------------------------------------
        self.dW1: list[list[float]] = [[0.0] * hid_dim for _ in range(in_dim)]
        self.db1: list[float] = [0.0] * hid_dim
        self.dW2: list[list[float]] = [[0.0] * out_dim for _ in range(hid_dim)]
        self.db2: list[float] = [0.0] * out_dim


    def zero_grad(self) -> None:
        """Resets all gradient accumulators (dW1, db1, dW2, db2) back to 0.0 before a new mini-batch."""
        self.dW1 = [[0.0] * self.hid_dim for _ in range(self.in_dim)]
        self.db1 = [0.0] * self.hid_dim
        self.dW2 = [[0.0] * self.out_dim for _ in range(self.hid_dim)]
        self.db2 = [0.0] * self.out_dim
        

    def forward(self, x: list[float]) -> list[float]:
        # 1. Save input for backward pass
        self.x = x

        # 2. Hidden Layer + ReLU
        # Copy biases to pre-allocate the list of size hid_dim (128)
        h = list(self.b1)

        for i in range(self.in_dim):
            xi = x[i]
            if xi == 0.0:
                continue  # Skip dead pixels across all 128 hidden units
            w1_row = self.W1[i]
            for j in range(self.hid_dim):
                h[j] += xi * w1_row[j]

        # Apply ReLU activation: max(0.0, z1_j)
        self.h = [val if val > 0.0 else 0.0 for val in h]

        # 3. Output Layer (Logits)
        # Copy biases to pre-allocate the list of size out_dim (10)
        z2 = list(self.b2)

        for j in range(self.hid_dim):
            hj = self.h[j]
            if hj == 0.0:
                continue  # Skip inactive ReLU units across all 10 outputs
            w2_row = self.W2[j]
            for k in range(self.out_dim):
                z2[k] += hj * w2_row[k]

        # 4. Numerically Stable Softmax
        max_z = max(z2)
        exps = [math.exp(z - max_z) for z in z2]
        sum_exps = sum(exps)

        self.probs = [e / sum_exps for e in exps]
        return self.probs


    def compute_loss(self, probs: list[float], target_label: int) -> float:
        """
        Computes scalar Cross-Entropy Loss for a single prediction:
        L = -ln(probs[target_label] + 1e-10)
        """
        # TODO: Return Cross-Entropy loss using math.log()
        return -math.log(probs[target_label] + 1e-10)
        

    def backward(self, target_label: int) -> None:
        """
        Computes gradients for a single image (using cached self.x, self.h, self.probs)
        and ACCUMULATES (+=) them into self.dW1, self.db1, self.dW2, self.db2.

        Steps to implement:
        1. Output logit gradient dz2 of shape (10,):
           dz2[k] = probs[k] - (1.0 if k == target_label else 0.0)
        2. Accumulate Layer 2 gradients:
           For k in 0..9:
             db2[k] += dz2[k]
           For j in 0..127 and k in 0..9:
             dW2[j][k] += h[j] * dz2[k]
        3. Pull gradient back to hidden layer (dh) & pass through ReLU gate (dz1) of shape (128,):
           For j in 0..127:
             If h[j] <= 0.0, then dz1[j] = 0.0 (ReLU gate was closed!).
             Otherwise, dz1[j] = sum_k(W2[j][k] * dz2[k])
        4. Accumulate Layer 1 gradients:
           For j in 0..127:
             db1[j] += dz1[j]
           For i in 0..783:
             (Speed tip: if x[i] == 0.0, continue! Because 0.0 * dz1[j] adds nothing!)
             For j in 0..127:
               dW1[i][j] += x[i] * dz1[j]
        """
        # TODO: Implement backward pass and accumulate (+=) into dW1, db1, dW2, db2
        dz2 = list(self.probs)
        dz2[target_label] -= 1.0

        for k in range(self.out_dim):
            self.db2[k] += dz2[k]

        dz1 = [0.0] * self.hid_dim
        for j in range(self.hid_dim):
            hj = self.h[j]
            if hj <= 0.0:
                continue
            dw2_row = self.dW2[j]
            w2_row = self.W2[j]
            grad_sum = 0.0

            for k in range(self.out_dim):
                dz2_k = dz2[k]
                dw2_row[k] += hj * dz2_k
                grad_sum += w2_row[k] * dz2_k

            dz1[j] = grad_sum

        for j in range(self.hid_dim):
            self.db1[j] += dz1[j]

        for i in range(self.in_dim):
            xi = self.x[i]
            if xi == 0.0:
                continue
            dw1_row = self.dW1[i]
            for j in range(self.hid_dim):
                dw1_row[j] += xi * dz1[j]


    def step(self, lr: float, batch_size: int) -> None:
        """
        Applies one mini-batch gradient descent update to W1, b1, W2, b2.
        Tip: Compute `scale = lr / batch_size` once, then subtract `scale * grad` from each weight.
        """
        # TODO: Update self.W1, self.b1, self.W2, self.b2
        scale = lr / batch_size

        for i in range(self.in_dim):
            w1_row = self.W1[i]
            dw1_row = self.dW1[i]
            for j in range(self.hid_dim):
                dw = dw1_row[j]
                if dw != 0.0:
                    w1_row[j] -= scale * dw

        for j in range(self.hid_dim):
            self.b1[j] -= scale * self.db1[j]

        for j in range(self.hid_dim):
            w2_row = self.W2[j]
            dw2_row = self.dW2[j]
            for k in range(self.out_dim):
                w2_row[k] -= scale * dw2_row[k]

        for k in range(self.out_dim):
            self.b2[k] -= scale * self.db2[k]

    def predict(self, x: list[float]) -> int:
        """Runs forward(x) and returns the integer index (0-9) with the highest probability."""
        # TODO: Return argmax of self.forward(x)
        probs = self.forward(x)
        return max(range(self.out_dim), key=probs.__getitem__)
import random
import time
from deep_network import NeuralNetwork
from mnist_loader import load_images, load_labels


def evaluate(model: NeuralNetwork, X_test: list[list[float]], y_test: list[int]) -> float:
    """Computes classification accuracy (0.0 to 100.0%) on a test dataset."""
    correct = 0
    for x, y in zip(X_test, y_test):
        if model.predict(x) == y:
            correct += 1
    return (correct / len(y_test)) * 100.0


def train(
    model: NeuralNetwork,
    X_train: list[list[float]],
    y_train: list[int],
    X_test: list[list[float]],
    y_test: list[int],
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.1,
) -> None:
    """Runs mini-batch SGD training and logs loss and accuracy per epoch."""
    num_samples = len(X_train)
    indices = list(range(num_samples))

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        # Shuffle training indices before each epoch
        random.shuffle(indices)

        total_loss = 0.0

        # Mini-batch loop
        for batch_start in range(0, num_samples, batch_size):
            batch_indices = indices[batch_start : batch_start + batch_size]
            actual_batch_size = len(batch_indices)

            # 1. Reset gradients before the mini-batch
            model.zero_grad()

            # 2. Accumulate gradients over every image in the mini-batch
            for idx in batch_indices:
                x = X_train[idx]
                y = y_train[idx]

                probs = model.forward(x)
                total_loss += model.compute_loss(probs, y)
                model.backward(y)

            # 3. Update weights once per mini-batch
            model.step(lr=lr, batch_size=actual_batch_size)

        # Compute epoch metrics
        avg_loss = total_loss / num_samples
        test_acc = evaluate(model, X_test, y_test)
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Test Acc: {test_acc:.2f}% | "
            f"Time: {elapsed:.2f}s"
        )


def main() -> None:
    # 1. Initialize model
    model = NeuralNetwork(in_dim=784, hid1_dim=128, hid2_dim=128, out_dim=10, seed=42)

    # 2. Load real MNIST data
    MAX_TRAIN = 15000
    MAX_TEST = 2000

    print("Loading real MNIST dataset from data/...")
    X_train = load_images("data/train-images-idx3-ubyte", max_images=MAX_TRAIN)
    y_train = load_labels("data/train-labels-idx1-ubyte")[:len(X_train)]

    X_test = load_images("data/t10k-images-idx3-ubyte", max_images=MAX_TEST)
    y_test = load_labels("data/t10k-labels-idx1-ubyte")[:len(X_test)]

    # 3. Train the model (matching your train() signature!)
    print("Starting training...")
    train(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        epochs=10,
        batch_size=32,
        lr=0.1,
    )

    # 4. Save weights for draw_pad.py
    model.save_weights("weights.json")


if __name__ == "__main__":
    main()
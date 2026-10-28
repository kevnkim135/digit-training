import struct

def load_labels(filepath: str) -> list[int]:
    """Reads an IDX1-ubyte label file and returns a list of integer labels (0-9)."""
    with open(filepath, "rb") as f:
        # Read 8-byte Big-Endian header: magic number (2049) and number of labels
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in {filepath} (expected 2049)")
        
        # Every remaining byte is an unsigned integer (0-9)
        raw_bytes = f.read()
        return list(raw_bytes)


def load_images(filepath: str, max_images: int | None = None) -> list[list[float]]:
    """
    Reads an IDX3-ubyte image file and returns a 2D list of shape (N, 784),
    with pixel values normalized to floats in [0.0, 1.0].
    """
    with open(filepath, "rb") as f:
        # Read 16-byte Big-Endian header: magic (2051), count, rows (28), cols (28)
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in {filepath} (expected 2051)")
        
        if max_images is not None:
            num_images = min(num_images, max_images)
            
        stride = rows * cols  # 28 * 28 = 784 pixels per image
        raw_bytes = f.read(num_images * stride)
        
        # Convert each byte (0-255) into a float in [0.0, 1.0] and group by 784
        images = []
        for i in range(num_images):
            start = i * stride
            img_bytes = raw_bytes[start : start + stride]
            images.append([b / 255.0 for b in img_bytes])
            
        return images


def print_ascii_digit(image: list[float], label: int) -> None:
    """Prints a 784-float MNIST image as a 28x28 ASCII grid in the terminal."""
    print(f"\n--- Label: {label} ---")
    for r in range(28):
        row_str = ""
        for c in range(28):
            pixel = image[r * 28 + c]
            if pixel > 0.75:
                row_str += "#"
            elif pixel > 0.25:
                row_str += "."
            else:
                row_str += " "
        print(row_str)


# Quick sanity test when running `python3 src/mnist_loader.py` directly
if __name__ == "__main__":
    print("Loading first 5 test images...")
    test_images = load_images("data/t10k-images-idx3-ubyte", max_images=5)
    test_labels = load_labels("data/t10k-labels-idx1-ubyte")
    
    print(f"Loaded {len(test_images)} images, each of length {len(test_images[0])} floats.")
    print_ascii_digit(test_images[0], test_labels[0])
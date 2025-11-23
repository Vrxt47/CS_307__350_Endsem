import numpy as np
import matplotlib.pyplot as plt

def binary_to_bipolar(pattern):
    """Converts 0/1 data to -1/1 data."""
    return np.where(pattern == 0, -1, 1)

def bipolar_to_binary(pattern):
    """Converts -1/1 data back to 0/1 data."""
    return np.where(pattern == -1, 0, 1)

def train_hopfield(patterns):
    num_neurons = patterns[0].size
    weights = np.zeros((num_neurons, num_neurons))

    for pattern in patterns:
        pattern = pattern.reshape(-1, 1)
        weights += np.dot(pattern, pattern.T)

    np.fill_diagonal(weights, 0)
    return weights / len(patterns)

def recall(weights, input_pattern, max_iterations=100):
    num_neurons = input_pattern.size
    state = input_pattern.copy()

    for _ in range(max_iterations):
        for i in range(num_neurons):
            net_input = np.dot(weights[i], state)
            state[i] = 1 if net_input >= 0 else -1

    return state

def plot_results(original, noisy, recalled):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original, cmap='binary')
    axes[0].set_title("Original Pattern")
    axes[0].axis('off')

    axes[1].imshow(noisy, cmap='binary')
    axes[1].set_title("Noisy Input (Corrupted)")
    axes[1].axis('off')

    axes[2].imshow(recalled, cmap='binary')
    axes[2].set_title("Recalled Pattern (Fixed)")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    np.random.seed(42)

    shape = (10, 10)
    patterns = [
        np.random.randint(0, 2, shape),
        np.random.randint(0, 2, shape),
        np.random.randint(0, 2, shape),
    ]

    bipolar_patterns = [binary_to_bipolar(p.flatten()) for p in patterns]
    weights = train_hopfield(bipolar_patterns)

    print("Training Complete using 3 random patterns.")

    target_pattern = patterns[0]
    noisy_pattern = target_pattern.copy()

    noise_level = 0.1
    num_flips = int(noise_level * target_pattern.size)

    indices = np.random.choice(target_pattern.size, num_flips, replace=False)
    flat_noisy = noisy_pattern.flatten()

    for idx in indices:
        flat_noisy[idx] = 1 - flat_noisy[idx] 

    noisy_pattern = flat_noisy.reshape(shape)

    bipolar_test = binary_to_bipolar(noisy_pattern.flatten())
    recalled_state = recall(weights, bipolar_test)

    recalled_pattern = bipolar_to_binary(recalled_state).reshape(shape)

    plot_results(target_pattern, noisy_pattern, recalled_pattern)

    if np.array_equal(target_pattern, recalled_pattern):
        print("\nSUCCESS: The network successfully repaired the image!")
    else:
        print("\nFAILURE: The network could not fully repair the image (Capacity exceeded or too much noise).")
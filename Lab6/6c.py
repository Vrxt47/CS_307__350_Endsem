import numpy as np
import matplotlib.pyplot as plt

def binary_to_bipolar(pattern):
    return np.where(pattern == 0, -1, 1)

def train_hopfield(patterns):
    num_neurons = patterns[0].size
    weights = np.zeros((num_neurons, num_neurons))
    for pattern in patterns:
        pattern = pattern.reshape(-1, 1)
        weights += np.dot(pattern, pattern.T)
    np.fill_diagonal(weights, 0)
    return weights / len(patterns)

def recall(weights, input_pattern, max_iterations=20):
    num_neurons = input_pattern.size
    state = input_pattern.copy()
    for _ in range(max_iterations):
        for i in range(num_neurons):
            net_input = np.dot(weights[i], state)
            state[i] = 1 if net_input >= 0 else -1
    return state

def test_noise_tolerance():
    num_neurons = 100      
    num_patterns = 3       
    trials_per_level = 50  

    noise_levels = np.arange(0.0, 0.55, 0.05)
    success_rates = []

    print(f"Testing Noise Tolerance for {num_patterns} stored patterns...")

    base_patterns = [binary_to_bipolar(np.random.randint(0, 2, (10, 10)).flatten()) for _ in range(num_patterns)]
    weights = train_hopfield(base_patterns)

    for level in noise_levels:
        successes = 0

        for _ in range(trials_per_level):
            target = base_patterns[np.random.randint(0, num_patterns)]

            noisy = target.copy()
            num_flips = int(level * num_neurons)

            indices = np.random.choice(num_neurons, num_flips, replace=False)
            noisy[indices] *= -1

            recalled = recall(weights, noisy)

            if np.array_equal(recalled, target):
                successes += 1

        rate = successes / trials_per_level
        success_rates.append(rate)
        print(f"Noise: {int(level*100)}% -> Success Rate: {rate:.2f}")

    plt.figure(figsize=(10, 6))
    plt.plot(noise_levels * 100, success_rates, marker='o', linewidth=2, color='purple')

    plt.title(f"Error Correcting Capability (Load = {num_patterns} patterns)")
    plt.xlabel("Noise Level (% of bits flipped)")
    plt.ylabel("Probability of Perfect Recall")
    plt.grid(True)
    plt.xticks(np.arange(0, 60, 5))
    plt.ylim(-0.05, 1.05)

    plt.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label="90% Reliability Threshold")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    np.random.seed(42)
    test_noise_tolerance()
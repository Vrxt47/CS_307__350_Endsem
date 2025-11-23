import numpy as np
import matplotlib.pyplot as plt

class NonStationaryBandit:
    def __init__(self, mean_reward=0):
        self.mean_reward = mean_reward
        self.random_walk_std = 0.01 
    def pull(self):
        
        reward = np.random.normal(self.mean_reward, 1.0)

        
        self.mean_reward += np.random.normal(0, self.random_walk_std)

        return reward

class EpsilonGreedyAgent:
    def __init__(self, n_arms, epsilon):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms) 

    def select_arm(self):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_arms)
        return np.argmax(self.values)

    def update(self, chosen_arm, reward):
        self.counts[chosen_arm] += 1
        n = self.counts[chosen_arm]
        value = self.values[chosen_arm]

        self.values[chosen_arm] = ((n - 1) / n) * value + (1 / n) * reward

def simulation(n_steps, n_arms, epsilon):
    bandits = [NonStationaryBandit(mean_reward=0) for _ in range(n_arms)]
    agent = EpsilonGreedyAgent(n_arms, epsilon)

    rewards = np.zeros(n_steps)

    true_means_history = np.zeros((n_steps, n_arms))

    for t in range(n_steps):
        for i, b in enumerate(bandits):
            true_means_history[t, i] = b.mean_reward

        chosen_arm = agent.select_arm()
        reward = bandits[chosen_arm].pull()
        agent.update(chosen_arm, reward)

        rewards[t] = reward

    return rewards, true_means_history, agent

def plot_results(rewards, true_means_history, agent):
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 1, 1)
    plt.plot(true_means_history)
    plt.title("The Environment: True Bandit Means Drifting Over Time (Random Walk)")
    plt.xlabel("Steps")
    plt.ylabel("True Mean Reward")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    window = 50
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
    plt.plot(moving_avg, color='green')
    plt.title(f"The Agent: Average Reward (Moving Window {window})")
    plt.xlabel("Steps")
    plt.ylabel("Average Reward")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nFinal Statistics:")
    print(f"Total Reward: {np.sum(rewards):.2f}")
    print(f"Average Reward: {np.mean(rewards):.3f}")

    print("\nComparing Estimates vs Reality (Final Step):")
    print(f"{'Arm':<5} | {'Real Mean':<12} | {'Agent Est':<12} | {'Times Picked'}")
    print("-" * 50)
    for i in range(len(agent.values)):
        real = true_means_history[-1, i]
        est = agent.values[i]
        count = int(agent.counts[i])
        print(f"{i:<5} | {real:<12.3f} | {est:<12.3f} | {count}")

if __name__ == "__main__":
    N_STEPS = 2000
    EPSILON = 0.1
    N_ARMS = 5

    rewards, history, agent = simulation(N_STEPS, N_ARMS, EPSILON)
    plot_results(rewards, history, agent)
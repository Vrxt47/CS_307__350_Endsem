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

class EpsilonGreedyAlpha:
    def __init__(self, n_arms, epsilon, alpha=0.1):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.alpha = alpha
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.action_history = []
        self.reward_history = []

    def select_arm(self):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_arms)
        return np.argmax(self.values)

    def update(self, chosen_arm, reward):
        self.counts[chosen_arm] += 1
        self.values[chosen_arm] += self.alpha * (reward - self.values[chosen_arm])

        self.action_history.append(chosen_arm)
        self.reward_history.append(reward)

def simulation(n_steps, bandits, epsilon):
    n_arms = len(bandits)
    agent = EpsilonGreedyAlpha(n_arms, epsilon)

    cumulative_rewards = np.zeros(n_steps)
    mean_rewards_history = np.zeros((n_steps, n_arms))

    for t in range(n_steps):
        for i, bandit in enumerate(bandits):
            mean_rewards_history[t, i] = bandit.mean_reward

        chosen_arm = agent.select_arm()
        reward = bandits[chosen_arm].pull()
        agent.update(chosen_arm, reward)

        cumulative_rewards[t] = reward

    return agent, cumulative_rewards, mean_rewards_history

def main():
    n_steps = 10000
    epsilon = 0.1
    n_arms = 10

    non_stationary_bandits = [NonStationaryBandit() for _ in range(n_arms)]

    agent_ns, rewards_ns, mean_rewards_history = simulation(n_steps, non_stationary_bandits, epsilon)

    plt.figure(figsize=(15, 6))

    plt.subplot(1, 2, 1)
    window = 100
    moving_avg = np.convolve(rewards_ns, np.ones(window)/window, mode='valid')
    plt.plot(moving_avg)
    plt.xlabel('Steps')
    plt.ylabel('Average Reward')
    plt.title('Agent Performance (Moving Average)')

    plt.subplot(1, 2, 2)
    for i in range(3):
        plt.plot(mean_rewards_history[:, i], label=f'True Mean Arm {i}')
        plt.scatter(n_steps, agent_ns.values[i], marker='x', s=100, label=f'Final Est Arm {i}')

    plt.title('Environment Drift (First 3 Arms)')
    plt.xlabel('Steps')
    plt.legend(loc='upper left')

    plt.tight_layout()
    plt.show()

    print("\nNon-stationary Bandit Results (Alpha = 0.1):")
    print(f"Total Reward: {np.sum(rewards_ns)}")
    print(f"Average Reward: {np.mean(rewards_ns):.3f}")

    print("\nFinal Arm Statistics:")
    for i in range(n_arms):
        print(f"Arm {i+1}:")
        print(f"  Final True Mean: {mean_rewards_history[-1, i]:.3f}")
        print(f"  Agent Estimate:  {agent_ns.values[i]:.3f}")
        print(f"  Times Selected:  {int(agent_ns.counts[i])}")

if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import poisson

MAX_BIKES = 20
MAX_MOVE = 5
RENT_REWARD = 10
MOVE_COST = 2
DISCOUNT = 0.9
PARKING_LIMIT = 10
PARKING_PENALTY = 4

LAMBDA_REQUESTS = [3, 4]
LAMBDA_RETURNS = [3, 2]

POISSON_UPPER_BOUND = 11
poisson_cache = {}

def get_poisson_prob(n, lam):
    key = (n, lam)
    if key not in poisson_cache:
        poisson_cache[key] = poisson.pmf(n, lam)
    return poisson_cache[key]

def expected_return(state, action, V):
    bikes1, bikes2 = state

    real_action = max(-bikes2, min(bikes1, action))
    real_action = max(-MAX_MOVE, min(MAX_MOVE, real_action))

    move_cost = 0
    if real_action > 0:
        count_to_pay = max(0, real_action - 1)
        move_cost = count_to_pay * MOVE_COST
    else:
        move_cost = abs(real_action) * MOVE_COST

    b1_morning = bikes1 - real_action
    b2_morning = bikes2 + real_action

    parking_cost = 0
    if b1_morning > PARKING_LIMIT:
        parking_cost += PARKING_PENALTY
    if b2_morning > PARKING_LIMIT:
        parking_cost += PARKING_PENALTY

    expected_r = -move_cost - parking_cost

    for req1 in range(POISSON_UPPER_BOUND):
        for req2 in range(POISSON_UPPER_BOUND):
            prob_req = get_poisson_prob(req1, LAMBDA_REQUESTS[0]) * \
                       get_poisson_prob(req2, LAMBDA_REQUESTS[1])

            valid_rent1 = min(b1_morning, req1)
            valid_rent2 = min(b2_morning, req2)

            reward_from_rent = (valid_rent1 + valid_rent2) * RENT_REWARD

            b1_after_rent = b1_morning - valid_rent1
            b2_after_rent = b2_morning - valid_rent2

            for ret1 in range(POISSON_UPPER_BOUND):
                for ret2 in range(POISSON_UPPER_BOUND):
                    prob_ret = get_poisson_prob(ret1, LAMBDA_RETURNS[0]) * \
                               get_poisson_prob(ret2, LAMBDA_RETURNS[1])

                    prob = prob_req * prob_ret

                    b1_final = min(MAX_BIKES, b1_after_rent + ret1)
                    b2_final = min(MAX_BIKES, b2_after_rent + ret2)

                    expected_r += prob * (reward_from_rent + DISCOUNT * V[b1_final, b2_final])

    return expected_r

def policy_iteration():
    policy = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1), dtype=int)
    V = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1))

    actions = np.arange(-MAX_MOVE, MAX_MOVE + 1)

    iteration = 0
    while True:
        print(f"Iteration {iteration}...")

        while True:
            delta = 0
            for i in range(MAX_BIKES + 1):
                for j in range(MAX_BIKES + 1):
                    v = V[i, j]
                    V[i, j] = expected_return((i, j), policy[i, j], V)
                    delta = max(delta, abs(v - V[i, j]))

            if delta < 1e-1:
                break

        policy_stable = True
        for i in range(MAX_BIKES + 1):
            for j in range(MAX_BIKES + 1):
                old_action = policy[i, j]

                action_returns = []
                for a in actions:
                    if (a >= 0 and a <= i) or (a < 0 and abs(a) <= j):
                        val = expected_return((i, j), a, V)
                        action_returns.append(val)
                    else:
                        action_returns.append(-float('inf'))

                best_action_idx = np.argmax(action_returns)
                best_action = actions[best_action_idx]

                policy[i, j] = best_action

                if old_action != best_action:
                    policy_stable = False

        if policy_stable:
            print("Policy Converged!")
            break
        iteration += 1

    return policy, V

final_policy, final_value = policy_iteration()
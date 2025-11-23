import numpy as np
import matplotlib.pyplot as plt

def plot_board(board, title="Chessboard"):
    sz = board.shape[0]
    plt.imshow(board, cmap='binary', vmin=0, vmax=1)

    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.xticks(np.arange(-0.5, sz, 1), [])
    plt.yticks(np.arange(-0.5, sz, 1), [])

    plt.title(title)

def solve_rooks(sz=8, max_iterations=100, threshold=-0.5):
    n = sz * sz

    weights = np.zeros((n, n))

    print("Initializing network weights...")
    for i in range(sz):
        for j in range(sz):
            for k in range(sz):
                for l in range(sz):
                    u = i * sz + j
                    v = k * sz + l

                    if u == v: continue 

                    if i == k or j == l:
                        weights[u, v] = -1

    state = np.zeros(n, dtype=int)
    random_indices = np.random.choice(n, sz, replace=False)
    state[random_indices] = 1

    initial_board = state.copy().reshape(sz, sz)

    print("Relaxing network...")
    history = [state.copy()]

    for it in range(max_iterations):
        new_state = state.copy()

        net_inputs = np.dot(weights, state)

        new_state = np.where(net_inputs > threshold, 1, 0)

        if np.array_equal(new_state, state):
            print(f"Converged after {it+1} iterations.")
            break

        state = new_state
        history.append(state.copy())

    final_board = state.reshape(sz, sz)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plot_board(initial_board, "Initial State (Random)")

    plt.subplot(1, 2, 2)
    plot_board(final_board, "Final State (Converged)")

    plt.tight_layout()
    plt.show()

    return final_board

if __name__ == "__main__":
    np.random.seed(42) 
    final_state = solve_rooks(sz=8)

    row_sums = np.sum(final_state, axis=1)
    col_sums = np.sum(final_state, axis=0)

    is_valid = np.all(row_sums <= 1) and np.all(col_sums <= 1)
    is_perfect = np.all(row_sums == 1) and np.all(col_sums == 1)

    print("\nValidation Report:")
    print(f"No Collisions: {is_valid}")
    print(f"All Rooks Placed (Perfect Solution): {is_perfect}")
    print(f"Rooks remaining: {int(np.sum(final_state))}")
# Chapter 9: tabular Q-learning, agent and environment in one screen
import numpy as np
rng = np.random.default_rng(9)
ROWS, COLS = 4, 5
GOAL, PIT, WALL = (0, 4), (1, 4), (1, 1)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left

def step(state, action):                             # the ENVIRONMENT
    r, c = state[0] + MOVES[action][0], state[1] + MOVES[action][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) == WALL:
        r, c = state                                  # bump: stay put
    if (r, c) == GOAL: return (r, c), 1.0, True       # REWARD
    if (r, c) == PIT:  return (r, c), -1.0, True
    return (r, c), -0.04, False                       # small cost of living

Q = np.zeros((ROWS, COLS, 4))
alpha, gamma, eps = 0.5, 0.95, 0.2
for episode in range(3_000):                          # the AGENT learns
    s, done = (3, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))
        s2, r, done = step(s, a)
        target = r if done else r + gamma * Q[s2].max()   # Bellman target
        Q[s][a] += alpha * (target - Q[s][a])             # TD update
        s = s2

arrows = "↑→↓←"
for r in range(ROWS):                                 # the learned POLICY
    print(" ".join("G" if (r, c) == GOAL else "X" if (r, c) == PIT else
                   "#" if (r, c) == WALL else arrows[int(np.argmax(Q[r, c]))]
                   for c in range(COLS)))

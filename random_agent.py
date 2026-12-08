import gymnasium as gym
import numpy as np

env = gym.make("LunarLander-v3")
env.action_space.seed(42)
scores = []
for episode in range(100):
    obs, info = env.reset(seed=episode)
    total_reward = 0.
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    scores.append(total_reward)  

print(f"{np.mean(scores):.1f}")
print(f"{min(scores):.1f} ")
print(f"{max(scores):.1f} ")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(scores, bins=20, color="tab:gray", edgecolor="white")
ax.axvline(np.mean(scores), color="tab:red", linewidth=2,
           label=f"Random agent average: {np.mean(scores):.1f}")
ax.axvline(200, color="tab:green", linewidth=2, linestyle="--",
           label="Solved threshold: 200")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlabel("Total reward in one game")
ax.set_ylabel("Number of games (out of 100)")
ax.set_title("Lunar Lander: random agent over 100 games")
ax.legend()
plt.tight_layout()
plt.savefig("random_agent.png")
plt.show()
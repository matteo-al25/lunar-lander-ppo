import matplotlib.pyplot as plt
import numpy as np

data = np.load("logs/sb3/evaluations.npz")
print(data.files)

timesteps = data["timesteps"]
results = data["results"]
print(results.shape)
print(timesteps[-1])
print(f"{np.mean(results[-1]):.1f}")
print(f"Last test round at {timesteps[-1]} steps: average {results[-1].mean():.1f}")

means = results.mean(axis=1)
stds = results.std(axis=1)

fig, ax = plt.subplots(figsize=(10, 5.5))
for i in range(results.shape[1]):
    ax.scatter(timesteps, results[:, i], color="tab:blue", alpha=0.15, s=12)
ax.fill_between(timesteps, means - stds, means + stds, color="tab:blue", alpha=0.2,
                label="Average ± 1 standard deviation")
ax.plot(timesteps, means, color="tab:blue", marker="o", linewidth=2,
        label="Average of 20 test games")
ax.axhline(200, color="tab:green", linestyle="--", linewidth=2, label="Solved threshold: 200")
ax.axhline(-176.3, color="tab:red", linestyle=":", linewidth=2, label="Random agent: -176.3")
ax.set_xlabel("Training steps")
ax.set_ylabel("Score in a test game")
ax.set_title("SB3 PPO on Lunar Lander: test scores during training")
ax.xaxis.set_major_formatter(lambda x, pos: f"{x/1000:.0f}k")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_sb3_training.png")
plt.show()
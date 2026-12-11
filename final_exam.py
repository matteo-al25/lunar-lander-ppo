import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from stable_baselines3 import PPO

# Settings

exam_seeds = range(10_000, 10_100)
reward_threshold = 200
max_fail_rate = 0.05
flag_x = 0.2
endings = ["landed", "crashed", "flew away", "hovered"]


class ActorCritic(nn.Module):

    # Same layers as in my_ppo.py, so the saved weights fit
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(8, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 4),
        )
        self.critic = nn.Sequential(
            nn.Linear(8, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )


def play_game(env, choose_action, seed, record=False):

    # One game: returns score, how it ended, where it ended, and frames for a GIF
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    frames = []
    terminated = False
    truncated = False
    while not (terminated or truncated):
        if record:
            frames.append(env.render())
        action = choose_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    if truncated:
        ending = "hovered"
    elif reward == 100:
        ending = "landed"
    elif abs(obs[0]) >= 1.0:
        ending = "flew away"
    else:
        ending = "crashed"
    return total_reward, ending, obs[0], frames


def take_exam(name, choose_action):

    # 100 games, then the numbers for the success rule
    env = gym.make("LunarLander-v3")
    scores, ending_list, x_list = [], [], []
    for seed in exam_seeds:
        score, ending, x, _ = play_game(env, choose_action, seed)
        scores.append(score)
        ending_list.append(ending)
        x_list.append(x)
    env.close()

    scores = np.array(scores)
    counts = {e: ending_list.count(e) for e in endings}
    landed_x = [x for x, e in zip(x_list, ending_list) if e == "landed"]
    between = sum(abs(x) <= flag_x for x in landed_x)
    fail_rate = 1 - counts["landed"] / len(scores)
    passed = scores.mean() >= reward_threshold and fail_rate <= max_fail_rate

    print(f"\n{name}")
    print(f"  Average score     {scores.mean():7.1f} +/- {scores.std():.1f}")
    print(f"  Worst / best      {scores.min():7.1f} / {scores.max():.1f}")
    for e in endings:
        print(f"  {e:<17} {counts[e]:4d}")
    print(f"  Landed between flags {between}, outside {len(landed_x) - between}")
    print(f"  Failure rate      {fail_rate:7.0%}  (rule: at most {max_fail_rate:.0%})")
    print(f"  Success rule      {'PASSED' if passed else 'NOT PASSED'}")

    # First landing between the flags, for the GIF
    gif_seed = next((s for s, e, x in zip(exam_seeds, ending_list, x_list)
                     if e == "landed" and abs(x) <= flag_x), None)
    return scores, counts, gif_seed


def save_gif(choose_action, seed, filename):
    
    # Replays one game with pictures: same seed + same choices = same game
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    _, _, _, frames = play_game(env, choose_action, seed, record=True)
    env.close()
    images = [Image.fromarray(f).resize((300, 200)) for f in frames[::2]]
    images[0].save(filename, save_all=True, append_images=images[1:], duration=40, loop=0)
    print(f"  Saved {filename} ({len(images)} frames, seed {seed})")


# Load both agents

own_agent = ActorCritic()
own_agent.load_state_dict(torch.load("models/own/best_model.pt"))
own_agent.eval()

sb3_agent = PPO.load("models/sb3/best_model", device="cpu")


def own_action(obs):
    with torch.no_grad():
        logits = own_agent.actor(torch.tensor(obs))
    return int(torch.argmax(logits))


def sb3_action(obs):
    action, _ = sb3_agent.predict(obs, deterministic=True)
    return int(action)


# The exam

own_scores, own_counts, own_gif_seed = take_exam("My PPO", own_action)
sb3_scores, sb3_counts, sb3_gif_seed = take_exam("SB3 PPO", sb3_action)

os.makedirs("logs", exist_ok=True)
np.savez("logs/final_exam.npz", own=own_scores, sb3=sb3_scores, seeds=np.array(exam_seeds))

print("\nGIFs")
if own_gif_seed is not None:
    save_gif(own_action, own_gif_seed, "landing_my_ppo.gif")
if sb3_gif_seed is not None:
    save_gif(sb3_action, sb3_gif_seed, "landing_sb3.gif")

# Plot: score distributions and how the games ended

own_color, sb3_color = "#9467bd", "#ff7f0e"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

all_scores = np.concatenate([own_scores, sb3_scores])
bins = np.arange(np.floor(all_scores.min() / 25) * 25, all_scores.max() + 25, 25)
ax1.hist(own_scores, bins=bins, histtype="step", linewidth=2, color=own_color,
         label=f"My PPO (average {own_scores.mean():.1f})")
ax1.hist(sb3_scores, bins=bins, histtype="step", linewidth=2, color=sb3_color,
         label=f"SB3 PPO (average {sb3_scores.mean():.1f})")
ax1.axvline(reward_threshold, color="gray", linestyle="--", linewidth=1.5, label="Goal: average 200")
ax1.set_xlabel("Score of one game")
ax1.set_ylabel("Number of games")
ax1.set_title("Scores in 100 exam games")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

x = np.arange(len(endings))
width = 0.38
bars_own = ax2.bar(x - width / 2 - 0.01, [own_counts[e] for e in endings], width,
                   color=own_color, label="My PPO")
bars_sb3 = ax2.bar(x + width / 2 + 0.01, [sb3_counts[e] for e in endings], width,
                   color=sb3_color, label="SB3 PPO")
ax2.bar_label(bars_own, padding=2)
ax2.bar_label(bars_sb3, padding=2)
ax2.set_xticks(x, endings)
ax2.set_ylabel("Number of games")
ax2.set_ylim(0, 110)
ax2.set_title("How the 100 games ended (rule: at most 5 not landed)")
ax2.legend(loc="upper right")
ax2.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("plot_final_exam.png")
plt.show()
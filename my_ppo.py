import os
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# Settings

num_envs = 16
num_steps = 1024
batch_size = num_envs * num_steps
minibatch_size = 64
n_epochs = 4
total_timesteps = 1_000_000
learning_rate = 3e-4
gamma = 0.999
gae_lambda = 0.98
clip_range = 0.2
ent_coef = 0.01
vf_coef = 0.5
max_grad_norm = 0.5
eval_every = 3
checkpoint_every = 6
n_eval_games = 20
reward_threshold = 200
seed = 42


def layer_init(layer, gain=np.sqrt(2)):

    # Orthogonal start weights
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(8, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 4), gain=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(8, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), gain=1.0),
        )

    def get_value(self, obs):
        return self.critic(obs)

    def get_action_and_value(self, obs, action=None):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs)


def evaluate(agent, n_games, first_seed=1000):
    # Test games

    env = gym.make("LunarLander-v3")
    scores = []
    for game in range(n_games):
        obs, info = env.reset(seed=first_seed + game)
        total_reward = 0.0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            with torch.no_grad():
                logits = agent.actor(torch.tensor(obs))
            action = int(torch.argmax(logits))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        scores.append(total_reward)
    env.close()
    return scores


os.makedirs("models/own/checkpoints", exist_ok=True)
os.makedirs("logs/own", exist_ok=True)

torch.manual_seed(seed)
agent = ActorCritic()
optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

envs = gym.make_vec("LunarLander-v3", num_envs=num_envs,
                    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

obs_buf = torch.zeros((num_steps, num_envs, 8))
actions = torch.zeros((num_steps, num_envs))
logprobs = torch.zeros((num_steps, num_envs))
rewards = torch.zeros((num_steps, num_envs))
dones = torch.zeros((num_steps, num_envs))
values = torch.zeros((num_steps, num_envs))

next_obs, info = envs.reset(seed=seed)
next_obs = torch.tensor(next_obs)
next_done = torch.zeros(num_envs)

num_rollouts = int(np.ceil(total_timesteps / batch_size))
eval_timesteps, eval_results = [], []
best_mean = -np.inf
start_time = time.time()

for rollout in range(1, num_rollouts + 1):

    # Play and record one rollout
    for step in range(num_steps):
        obs_buf[step] = next_obs
        dones[step] = next_done
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)
        actions[step] = action
        logprobs[step] = logprob
        values[step] = value.flatten()
        next_obs, reward, terminated, truncated, info = envs.step(action.numpy())
        rewards[step] = torch.tensor(reward)
        next_done = torch.tensor(np.logical_or(terminated, truncated)).float()
        next_obs = torch.tensor(next_obs)

    # Surprises and advantages (GAE)
    with torch.no_grad():
        next_value = agent.get_value(next_obs).flatten()
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(num_envs)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_not_done = 1.0 - next_done
            next_values = next_value
        else:
            next_not_done = 1.0 - dones[t + 1]
            next_values = values[t + 1]
        delta = rewards[t] + gamma * next_values * next_not_done - values[t]
        last_advantage = delta + gamma * gae_lambda * next_not_done * last_advantage
        advantages[t] = last_advantage
    returns = advantages + values      # what the critic should have predicted

    # Learn from the rollout
    b_obs = obs_buf.reshape(-1, 8)
    b_actions = actions.reshape(-1).long()
    b_logprobs = logprobs.reshape(-1)
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)

    for epoch in range(n_epochs):
        order = torch.randperm(batch_size)
        for start in range(0, batch_size, minibatch_size):
            mb = order[start:start + minibatch_size]
            _, new_logprob, entropy, new_value = agent.get_action_and_value(b_obs[mb], b_actions[mb])

            ratio = torch.exp(new_logprob - b_logprobs[mb])
            mb_advantages = b_advantages[mb]
            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

            policy_loss_1 = -mb_advantages * ratio
            policy_loss_2 = -mb_advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
            policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()
            value_loss = ((new_value.flatten() - b_returns[mb]) ** 2).mean()
            entropy_bonus = entropy.mean()

            loss = policy_loss - ent_coef * entropy_bonus + vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()

    # Save often, test regularly, stop when good enough
    timesteps_done = rollout * batch_size
    if rollout % checkpoint_every == 0:
        torch.save(agent.state_dict(), f"models/own/checkpoints/ppo_{timesteps_done}_steps.pt")

    if rollout % eval_every == 0:
        scores = evaluate(agent, n_eval_games)
        mean_score = np.mean(scores)
        eval_timesteps.append(timesteps_done)
        eval_results.append(scores)
        np.savez("logs/own/evaluations.npz", timesteps=np.array(eval_timesteps), results=np.array(eval_results))
        minutes = (time.time() - start_time) / 60
        print(f"Steps {timesteps_done:>9,} | test average {mean_score:7.1f} +/- {np.std(scores):5.1f} | {minutes:4.1f} min")
        if mean_score > best_mean:
            best_mean = mean_score
            torch.save(agent.state_dict(), "models/own/best_model.pt")
            print("  New best model saved")
        if mean_score >= reward_threshold:
            print(f"  Test average reached {reward_threshold}: stopping training")
            break

torch.save(agent.state_dict(), "models/own/ppo_final.pt")
envs.close()

# PPO vs SB3's PPO, test scores during training

own = np.load("logs/own/evaluations.npz")
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(own["timesteps"], own["results"].mean(axis=1), color="tab:purple", marker="o",
        linewidth=2, label="My PPO (from scratch)")
if os.path.exists("logs/sb3/evaluations.npz"):
    sb3 = np.load("logs/sb3/evaluations.npz")
    ax.plot(sb3["timesteps"], sb3["results"].mean(axis=1), color="tab:blue", marker="o",
            linewidth=2, label="SB3 PPO (library)")
ax.axhline(reward_threshold, color="tab:green", linestyle="--", linewidth=2, label="Solved threshold: 200")
ax.axhline(-176.3, color="tab:red", linestyle=":", linewidth=2, label="Random agent: -176.3")
ax.set_xlabel("Training steps")
ax.set_ylabel("Average score of 20 test games")
ax.set_title("Lunar Lander: my PPO vs SB3 PPO, same settings")
ax.xaxis.set_major_formatter(lambda x, pos: f"{x/1000:.0f}k")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_ppo_comparison.png")
plt.show()
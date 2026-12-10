import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3", render_mode="human")
model = PPO.load("ppo_lunar_first")
for episode in range(3):
    obs, info = env.reset(seed=episode)
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

env.close()
model = PPO.load("models/sb3/checkpoints/ppo_200000_steps")
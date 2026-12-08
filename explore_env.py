import gymnasium as gym

env =  gym.make("LunarLander-v3")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(0)
print(obs)
print(reward)
print(terminated)
print(truncated)
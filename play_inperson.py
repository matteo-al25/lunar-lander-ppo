import gymnasium as gym
from gymnasium.utils.play import play

env = gym.make("LunarLander-v3", render_mode="rgb_array")

play(
    env,
    keys_to_action={"w": 2, "a": 1, "d": 3},
    noop=0,
    fps=30,
    zoom=1.5
)
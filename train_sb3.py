from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, StopTrainingOnRewardThreshold


env = make_vec_env("LunarLander-v3", n_envs=16, seed=42)
eval_env = make_vec_env("LunarLander-v3", n_envs=1, seed=1000)

model = PPO("MlpPolicy", env, n_steps=1024, batch_size=64, n_epochs=4, 
            gamma=0.999, gae_lambda=0.98, ent_coef=0.01, verbose=1, seed=42, device="cpu")

# saves every 100,000 steps = 6,250 rounds x 16 games
checkpoint_callback = CheckpointCallback(save_freq=6_250, save_path="models/sb3/checkpoints/", name_prefix="ppo")

stop_callback = StopTrainingOnRewardThreshold(reward_threshold=200, verbose=1)
eval_callback = EvalCallback(eval_env, callback_on_new_best=stop_callback, eval_freq=3_125, 
                             n_eval_episodes=20, best_model_save_path="models/sb3/", log_path="logs/sb3/", verbose=1)

model.learn(total_timesteps=1_000_000, callback=[checkpoint_callback, eval_callback])
model.save("models/sb3/ppo_final")
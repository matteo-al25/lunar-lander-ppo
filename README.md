# Lunar Lander with PPO

This progragram is about an agent that learns how to land in Gymnasium's `LunarLander-v3`. I trained it two ways with the same settings:

- **SB3 PPO**: Stable-Baselines3's PPO, as a reference.
- **My PPO**: my own PPO written in PyTorch (CleanRL style).

## Results

Final exam: 100 games on new maps (seeds 10,000-10,099).

- **My PPO**: average 246.5, 98 landed, 2 hovered. PASSED.
- **SB3 PPO**: average 206.2, 98 landed, 2 hovered. PASSED.
- **My PPO, first run** (stopped early): average 190.0, 71 landed, 5 crashed, 24 hovered. NOT PASSED.

My PPO scored higher, but it also trained longer (983k steps vs 600k), so the comparison is not fair. Each agent was trained only once.

![Final exam](plot_final_exam.png)

My PPO landing:

![My PPO landing](landing_my_ppo.gif)

SB3 landing (same map):

![SB3 landing](landing_sb3.gif)

## Success rule

Over 100 test games on new maps:

- at most 5% of games end in a crash, flying away or hovering until the time limit
- the average score is at least 200 (the official "solved" threshold)

Safety first: a crash means losing the ship, so landing reliably matters more than landing perfectly. The 200 average makes sure the landings are also good.

For comparison, a random agent averages -176.3.

## How to run

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch "gymnasium[box2d]" stable-baselines3 matplotlib
```

- `random_agent.py`: random baseline
- `train_sb3.py`: train SB3 PPO
- `my_ppo.py`: train my own PPO (about 4 minutes on a CPU)
- `final_exam.py`: test both agents and make the plot and GIFs

## Method

PPO is an actor-critic method. The actor picks a button, the critic guesses the future score. Buttons that worked better than the critic expected become more likely, in small safe steps.

Both agents use RL Zoo's settings for Lunar Lander: 16 games in parallel, gamma 0.999, learning rate 0.0003, two 64-unit layers.

## What I learned

- **Hovering is a trap.** Around 150k-300k steps both agents learned to hover instead of crash. It avoids the crash penalty, but it is not landing.
- **The average can hide problems.** My first run stopped as soon as the average hit 200. In the exam it hovered in 24 of 100 games. Training longer fixed it.

Differences between my PPO and SB3: my PPO treats the time limit like a crash, trained longer, and tested on 50 games instead of 20.

## LLM use and borrowed code

I used Claude to complete the gap between the different sources and debug broken code.

- My PPO follows CleanRL's `ppo.py` (MIT licence).
- Settings come from RL Baselines3 Zoo (MIT licence).
- Stable-Baselines3 (MIT licence) is used for the reference agent.

## Sources

- [Gymnasium: Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [Hugging Face Deep RL Course, Unit 8 (PPO)](https://huggingface.co/learn/deep-rl-course/unit8/introduction)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/)
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo)
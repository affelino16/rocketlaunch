import argparse

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

ENV_ID = "LunarLander-v3"
MODEL_PATH = "ppo_lunarlander"


class ShowProgressCallback(BaseCallback):
    """Play one episode in a window every `show_every` timesteps so you can watch the agent improve."""

    def __init__(self, show_every):
        super().__init__()
        self.show_every = show_every
        self.next_show = 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.num_timesteps < self.next_show:
            return
        self.next_show = self.num_timesteps + self.show_every

        env = gym.make(ENV_ID, render_mode="human")
        obs, info = env.reset()
        total_reward = 0
        episode_over = False
        while not episode_over:
            action, _states = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            episode_over = terminated or truncated
        env.close()
        print(f"[{self.num_timesteps} steps] demo episode reward: {total_reward:.1f}")


def train(timesteps, show_every):
    # Parallel environments (no rendering while training, it is much faster)
    vec_env = make_vec_env(ENV_ID, n_envs=16)

    # Hyperparameters from RL Baselines3 Zoo, tuned for LunarLander
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        verbose=1,
    )
    callback = ShowProgressCallback(show_every) if show_every > 0 else None
    model.learn(total_timesteps=timesteps, callback=callback)
    model.save(MODEL_PATH)
    vec_env.close()
    print(f"Model saved to {MODEL_PATH}.zip")


def evaluate(episodes):
    model = PPO.load(MODEL_PATH)
    env = Monitor(gym.make(ENV_ID))
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=episodes, deterministic=True)
    env.close()
    # LunarLander counts as solved at an average reward of 200
    print(f"Mean reward over {episodes} episodes: {mean_reward:.1f} +/- {std_reward:.1f}")
    print("Solved!" if mean_reward >= 200 else "Not solved yet, try training longer.")


def watch(episodes):
    model = PPO.load(MODEL_PATH)

    # Separate env with a window to watch the trained agent
    env = gym.make(ENV_ID, render_mode="human")
    obs, info = env.reset(seed=42)  # The seed is set for reproducibility.

    for episode in range(1, episodes + 1):
        total_reward = 0
        episode_over = False
        while not episode_over:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            episode_over = terminated or truncated

        print(f"Episode {episode}: total reward {total_reward:.1f}")
        obs, info = env.reset()

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and watch a PPO agent landing a rocket in LunarLander.")
    parser.add_argument("mode", choices=["train", "eval", "watch"], help="what to do")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="training timesteps (train)")
    parser.add_argument("--show-every", type=int, default=0,
                        help="show one demo episode in a window every N timesteps during training (train, 0 = off)")
    parser.add_argument("--episodes", type=int, default=5, help="number of episodes (eval/watch)")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.timesteps, args.show_every)
    elif args.mode == "eval":
        evaluate(args.episodes)
    else:
        watch(args.episodes)

import argparse

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

ENV_ID = "LunarLander-v3"
MODEL_PATH = "ppo_lunarlander"


def train(timesteps):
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
    model.learn(total_timesteps=timesteps)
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
    parser.add_argument("--episodes", type=int, default=5, help="number of episodes (eval/watch)")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.timesteps)
    elif args.mode == "eval":
        evaluate(args.episodes)
    else:
        watch(args.episodes)

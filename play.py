import argparse
import time

import numpy as np

from dino_env import DinoEnv, OBS_DIM
from ppo import PPOAgent


def parse_arguments():
    parser = argparse.ArgumentParser(description="Watch the trained PPO agent play Chrome Dino")
    parser.add_argument("--model", type=str, default="checkpoints/ppo_real.pt")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--no-render", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    agent, metadata = PPOAgent.load(arguments.model, observation_dim=OBS_DIM, action_dim=3)
    print(f"Loaded {arguments.model}: {metadata}")
    environment = DinoEnv(render_mode=None if arguments.no_render else "human", max_steps=arguments.max_steps)
    lengths = []
    scores = []
    action_counts = [0, 0, 0]
    for episode in range(arguments.episodes):
        observation, _ = environment.reset(seed=100 + episode)
        for step in range(arguments.max_steps):
            action, _, _ = agent.act(observation, deterministic=True)
            action_counts[action] += 1
            observation, _, terminated, truncated, info = environment.step(action)
            if terminated or truncated:
                outcome = "crashed" if terminated else "survived the limit"
                print(f"episode {episode + 1}: {outcome}, steps {environment.steps}, score {info['score']}")
                lengths.append(environment.steps)
                scores.append(info["score"])
                break
        time.sleep(0.4)
    environment.close()
    print(
        f"mean steps {np.mean(lengths):.1f}, mean score {np.mean(scores):.1f}, "
        f"actions idle/jump/duck {action_counts}"
    )


if __name__ == "__main__":
    main()

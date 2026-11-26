import argparse
import csv
import os
import time

import numpy as np
import torch

from dino_env import BASE_SPEED, DinoEnv, MAX_SPEED, OBS_DIM
from ppo import PPOAgent, RolloutBuffer


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a PPO agent to play Chrome Dino")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--rollout", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=str, default="checkpoints/ppo_dino.pt")
    parser.add_argument("--log", type=str, default="training_log.csv")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--eval-max-steps", type=int, default=12000)
    parser.add_argument("--eval-speed", type=float, default=None)
    parser.add_argument("--train-speed-min", type=float, default=None)
    parser.add_argument("--train-speed-max", type=float, default=None)
    parser.add_argument("--reset-best", action="store_true")
    parser.add_argument("--save-history", action="store_true")
    parser.add_argument("--live-out", type=str, default=None)
    parser.add_argument("--live-every", type=int, default=0)
    return parser.parse_args()


def set_curriculum(environment, progress):
    if progress < 0.2:
        environment.type_weights = np.array([0.55, 0.45, 0.0])
    elif progress < 0.45:
        environment.type_weights = np.array([0.35, 0.3, 0.35])
    else:
        environment.type_weights = np.array([1.0, 1.0, 1.0])


def evaluate(agent, episodes, max_steps, start_speed=None):
    environment = DinoEnv(max_steps=max_steps)
    lengths = []
    scores = []
    for episode in range(episodes):
        observation, _ = environment.reset(seed=10_000 + episode)
        if start_speed is not None:
            environment.speed = float(start_speed)
        for _ in range(max_steps):
            action, _, _ = agent.act(observation, deterministic=True)
            observation, _, terminated, truncated, info = environment.step(action)
            if terminated or truncated:
                lengths.append(environment.steps)
                scores.append(info["score"])
                break
    environment.close()
    return float(np.mean(lengths)), float(np.std(lengths)), float(np.mean(scores))


def main():
    arguments = parse_arguments()
    torch.manual_seed(arguments.seed)
    np.random.seed(arguments.seed)

    os.makedirs(os.path.dirname(arguments.out) or ".", exist_ok=True)
    speed_min = arguments.train_speed_min if arguments.train_speed_min is not None else BASE_SPEED
    speed_max = arguments.train_speed_max if arguments.train_speed_max is not None else MAX_SPEED
    environment = DinoEnv(
        max_steps=arguments.max_steps,
        randomize_start_speed=True,
        speed_min=speed_min,
        speed_max=speed_max,
    )
    observation, _ = environment.reset(seed=arguments.seed)

    if arguments.resume:
        agent, extra = PPOAgent.load(arguments.resume, observation_dim=OBS_DIM, action_dim=3)
        start_timestep = extra.get("total_timesteps", 0)
        best_length = 0.0 if arguments.reset_best else extra.get("best_length", 0.0)
        last_eval_score = float(extra.get("eval_score", 0.0))
        print(f"Resumed from {arguments.resume} at step {start_timestep}")
    else:
        agent = PPOAgent(OBS_DIM, 3)
        start_timestep = 0
        best_length = 0.0
        last_eval_score = 0.0

    log_file = open(arguments.log, "w" if not arguments.resume else "a", newline="")
    log_writer = csv.writer(log_file)
    if log_file.tell() == 0:
        log_writer.writerow(
            ["timestep", "episode_reward", "episode_length", "eval_length", "eval_std", "eval_score", "best_length", "policy_loss", "value_loss", "entropy"]
        )
        log_file.flush()

    buffer = RolloutBuffer(arguments.rollout, OBS_DIM, agent.device)
    total_timesteps = start_timestep
    training_target = start_timestep + arguments.timesteps
    episode_rewards = []
    episode_lengths = []
    episode_reward = 0.0
    episode_length = 0
    rollout_index = 0
    started_at = time.time()

    while total_timesteps < training_target:
        relative_progress = (total_timesteps - start_timestep) / max(1, training_target - start_timestep)
        set_curriculum(environment, 1.0 if arguments.resume else relative_progress)
        buffer.clear()
        for _ in range(arguments.rollout):
            action, log_probability, value = agent.act(observation)
            next_observation, reward, terminated, truncated, _ = environment.step(action)
            buffer.store(observation, action, log_probability, value, reward, terminated or truncated)
            episode_reward += reward
            episode_length += 1
            observation = next_observation
            total_timesteps += 1
            if terminated or truncated:
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                episode_reward = 0.0
                episode_length = 0
                observation, _ = environment.reset()

        _, _, last_value = agent.act(observation, deterministic=True)
        progress = relative_progress
        losses = agent.update(buffer, last_value, progress=progress)
        rollout_index += 1

        mean_reward = float(np.mean(episode_rewards[-20:])) if episode_rewards else 0.0
        mean_length = float(np.mean(episode_lengths[-20:])) if episode_lengths else 0.0
        elapsed = time.time() - started_at
        speed = (total_timesteps - start_timestep) / max(elapsed, 1.0)
        print(
            f"step {total_timesteps:>9} | episode {mean_length:6.1f} steps, reward {mean_reward:7.2f} "
            f"| {speed:6.0f} steps/s | policy {losses['policy_loss']:7.4f} value {losses['value_loss']:7.3f} "
            f"entropy {losses['entropy']:.3f}",
            flush=True,
        )
        log_writer.writerow(
            [total_timesteps, mean_reward, mean_length, "", "", "", best_length, losses["policy_loss"], losses["value_loss"], losses["entropy"]]
        )
        log_file.flush()

        if arguments.live_out and arguments.live_every > 0 and rollout_index % arguments.live_every == 0:
            agent.save(
                arguments.live_out,
                extra={
                    "total_timesteps": total_timesteps,
                    "best_length": best_length,
                    "eval_score": last_eval_score,
                },
            )

        if rollout_index % arguments.eval_every == 0 or total_timesteps >= training_target:
            eval_length, eval_std, eval_score = evaluate(
                agent,
                arguments.eval_episodes,
                arguments.eval_max_steps,
                start_speed=arguments.eval_speed,
            )
            if eval_length > best_length:
                best_length = eval_length
                agent.save(
                    arguments.out,
                    extra={"total_timesteps": total_timesteps, "best_length": best_length, "eval_score": eval_score},
                )
            last_eval_score = eval_score
            agent.save(
                arguments.out.replace(".pt", "_last.pt"),
                extra={"total_timesteps": total_timesteps, "best_length": best_length, "eval_score": eval_score},
            )
            if arguments.save_history:
                history_path = os.path.join(os.path.dirname(arguments.out) or ".", "history", f"ppo_{total_timesteps}.pt")
                os.makedirs(os.path.dirname(history_path), exist_ok=True)
                agent.save(
                    history_path,
                    extra={"total_timesteps": total_timesteps, "best_length": best_length, "eval_score": eval_score},
                )
            print(
                f"  eval: {eval_length:6.1f} +/- {eval_std:5.1f} steps, score {eval_score:6.1f}, best {best_length:6.1f}",
                flush=True,
            )
            log_writer.writerow([total_timesteps, "", "", eval_length, eval_std, eval_score, best_length, "", "", ""])
            log_file.flush()

    environment.close()
    log_file.close()
    print(f"Done. Best checkpoint: {arguments.out}")


if __name__ == "__main__":
    main()

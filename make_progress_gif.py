import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from dino_env import DinoEnv, OBS_DIM
from ppo import PPOAgent


def parse_arguments():
    parser = argparse.ArgumentParser(description="Render training progress as a GIF")
    parser.add_argument("--history", type=str, default="checkpoints/history")
    parser.add_argument("--log", type=str, default="training_log.csv")
    parser.add_argument("--out", type=str, default="training_progress.gif")
    parser.add_argument("--curve", type=str, default="training_curve.png")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--speed", type=float, default=8.6)
    parser.add_argument("--select", type=str, default=None, help="Comma separated training steps")
    return parser.parse_args()


def load_snapshots(history_dir, count=4, select=None):
    paths = sorted(Path(history_dir).glob("ppo_*.pt"), key=lambda path: int(path.stem.split("_")[1]))
    if not paths:
        raise SystemExit("No history checkpoints found")
    if select:
        available = {int(path.stem.split("_")[1]): path for path in paths}
        chosen = []
        for step in select.split(","):
            step = int(step)
            closest = min(available, key=lambda known: abs(known - step))
            chosen.append(available[closest])
        return chosen
    if len(paths) <= count:
        return paths
    indices = [round(index * (len(paths) - 1) / (count - 1)) for index in range(count)]
    return [paths[index] for index in indices]


def run_episode(path, frames, speed):
    agent, metadata = PPOAgent.load(str(path), observation_dim=OBS_DIM, action_dim=3)
    environment = DinoEnv(render_mode="rgb_array", max_steps=frames)
    observation, _ = environment.reset(seed=7)
    environment.speed = speed
    captured = []
    survived = 0
    for step in range(frames):
        action, _, _ = agent.act(observation, deterministic=True)
        observation, _, terminated, truncated, info = environment.step(action)
        captured.append(environment.render())
        survived = step + 1
        if terminated or truncated:
            break
    crashed = bool(terminated)
    environment.close()
    while len(captured) < frames:
        captured.append(captured[-1])
    duration = metadata.get("extra", {}).get("total_timesteps", "?")
    return captured, survived, crashed, duration


def label_frame(frame, title, subtitle, crashed):
    image = Image.fromarray(frame).resize((600, 160), Image.BILINEAR)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, 600, 30), fill=(255, 255, 255))
    draw.text((6, 4), title, fill=(30, 30, 30), font=font)
    draw.text((6, 16), subtitle, fill=(80, 80, 80), font=font)
    if crashed:
        draw.rectangle((230, 60, 370, 90), fill=(255, 255, 255), outline=(180, 40, 40))
        draw.text((266, 71), "CRASHED", fill=(180, 40, 40), font=font)
    return image


def make_gif(snapshots, frames, speed, out):
    panels = []
    for path in snapshots:
        frames_data, survived, crashed, duration = run_episode(path, frames, speed)
        title = f"{int(duration):,} steps" if duration != "?" else path.stem
        subtitle = f"speed {speed:.1f} | survived {survived} frames"
        if crashed:
            subtitle += f" | crashed at {survived}"
        else:
            subtitle += " | still alive"
        panels.append((frames_data, title, subtitle, survived, crashed))
        print(f"{path.name}: survived {survived}/{frames} frames" + (" (crashed)" if crashed else ""))

    gif_frames = []
    for index in range(0, frames, 2):
        images = []
        for frames_data, title, subtitle, survived, crashed in panels:
            show_crash = crashed and index >= survived
            images.append(label_frame(frames_data[index], title, subtitle, show_crash))
        width = images[0].width
        height = sum(image.height for image in images)
        composite = Image.new("RGB", (width, height), (255, 255, 255))
        offset = 0
        for image in images:
            composite.paste(image, (0, offset))
            offset += image.height
        gif_frames.append(composite)

    gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:], duration=66, loop=0)
    print(f"saved {out}")


def make_curve(log_path, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = []
    episodes = []
    eval_steps = []
    eval_lengths = []
    with open(log_path, newline="") as handle:
        for row in csv.DictReader(handle):
            step = int(row["timestep"])
            if row["episode_length"]:
                steps.append(step)
                episodes.append(float(row["episode_length"]))
            if row["eval_length"]:
                eval_steps.append(step)
                eval_lengths.append(float(row["eval_length"]))

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(steps, episodes, color="#9ecae1", linewidth=1, label="episode length")
    if len(steps) > 50:
        window = 50
        smooth = np.convolve(episodes, np.ones(window) / window, mode="valid")
        axis.plot(steps[window - 1:], smooth, color="#3182bd", linewidth=2, label=f"{window}-run average")
    axis.plot(eval_steps, eval_lengths, color="#e6550d", linewidth=2, marker="o", markersize=3, label="evaluation")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("survived frames")
    axis.set_title("PPO training progress on the real T-Rex physics")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(out, dpi=130)
    plt.close(figure)
    print(f"saved {out}")


def main():
    arguments = parse_arguments()
    snapshots = load_snapshots(arguments.history, count=4, select=arguments.select)
    print("snapshots:", [path.name for path in snapshots])
    make_gif(snapshots, arguments.frames, arguments.speed, arguments.out)
    make_curve(arguments.log, arguments.curve)


if __name__ == "__main__":
    main()

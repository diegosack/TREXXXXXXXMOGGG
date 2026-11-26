import argparse
import time

import numpy as np

from browser_dino import BrowserDino
from dino_observation import OBS_DIM
from dino_shield import shield_action
from ppo import PPOAgent


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run the PPO agent in the real wayou/t-rex-runner game")
    parser.add_argument("--model", type=str, default="checkpoints/ppo_real.pt")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument("--start-speed", type=float, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--record", type=str, default=None, help="Optional GIF output path")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    agent, metadata = PPOAgent.load(arguments.model, observation_dim=OBS_DIM, action_dim=3)
    print(f"Loaded {arguments.model}: {metadata}")

    browser = BrowserDino(headless=arguments.headless)
    frames = []
    results = []
    try:
        for episode in range(arguments.episodes):
            browser.reset(start_speed=arguments.start_speed)
            print(f"episode {episode + 1}: started" + (f" at speed {arguments.start_speed}" if arguments.start_speed else ""))
            started_at = time.perf_counter()
            next_frame = started_at
            frames = []
            last_report = 0.0
            survived = False
            while True:
                now = time.perf_counter()
                if now < next_frame:
                    time.sleep(next_frame - now)
                next_frame += 1.0 / arguments.fps

                state = browser.state()
                if state is None:
                    continue
                if state["crashed"] or not state["playing"]:
                    break

                observation = browser.observation(state)
                action, _, _ = agent.act(observation, deterministic=True)
                action = shield_action(state, action)
                browser.apply_action(action)

                elapsed = time.perf_counter() - started_at
                if arguments.record and browser.frames % 2 == 0:
                    frames.append(browser.page.screenshot(type="jpeg", quality=80))

                if elapsed - last_report >= 1.0:
                    nearest = state["obstacles"][0] if state["obstacles"] else None
                    nearest_text = ""
                    if nearest:
                        nearest_text = (
                            f" | next {nearest['type']} dx {nearest['x'] - state['dino']['x']:5.0f}"
                            f" y {nearest['y']:3.0f}"
                        )
                    print(
                        f"  t {elapsed:5.1f}s speed {state['speed']:5.2f} "
                        f"score {round(state['distance'] * 0.025):5.0f}{nearest_text}",
                        flush=True,
                    )
                    last_report = elapsed

                if elapsed >= arguments.max_seconds:
                    survived = True
                    break

            browser.release_all()
            elapsed = time.perf_counter() - started_at
            if survived:
                print(
                    f"episode {episode + 1}: survived {elapsed:.1f}s "
                    f"({browser.frames} frames), score {round(state['distance'] * 0.025)}"
                )
            else:
                print(
                    f"episode {episode + 1}: crashed after {elapsed:.1f}s "
                    f"({browser.frames} frames), score {round(state['distance'] * 0.025)}"
                )
            results.append((survived, browser.frames, state["distance"] * 0.025))
            if arguments.record:
                save_gif(frames, arguments.record)
                print(f"recorded {arguments.record} ({len(frames)} frames)")
    finally:
        browser.close()

    if results:
        print(
            f"mean frames {np.mean([result[1] for result in results]):.1f}, "
            f"mean score {np.mean([result[2] for result in results]):.1f}"
        )


def save_gif(frames, path):
    if not frames:
        return
    from io import BytesIO

    from PIL import Image

    images = [Image.open(BytesIO(frame)).convert("RGB") for frame in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=66, loop=0)


if __name__ == "__main__":
    main()

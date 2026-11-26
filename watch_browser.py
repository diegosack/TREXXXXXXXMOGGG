import argparse
import time

from browser_env import BrowserDinoEnv
from dino_observation import OBS_DIM
from dino_shield import shield_action
from ppo import PPOAgent


def parse_arguments():
    parser = argparse.ArgumentParser(description="Watch the PPO agent play the original T-Rex runner")
    parser.add_argument("--model", type=str, default="checkpoints/ppo_browser_last.pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=100_000)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--snapshot", type=str, default=None)
    parser.add_argument("--snapshot-frames", type=int, default=240)
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    agent, metadata = PPOAgent.load(arguments.model, observation_dim=OBS_DIM, action_dim=3)
    print(f"Loaded {arguments.model}: {metadata}", flush=True)

    environment = BrowserDinoEnv(
        headless=arguments.headless,
        max_steps=arguments.max_frames,
        arcade_display=True,
        viewport=(800, 300),
    )
    page = environment.browser.page

    total_frames = 0
    action_names = ("idle", "jump", "duck")
    try:
        for episode in range(arguments.episodes):
            environment.browser.start_arcade_display()
            environment.browser.fast_setup()
            page.evaluate("() => { document.title = 'T-Rex AI - PPO trained on the original game'; }")
            observation, info = environment.reset()
            done = False
            started = time.perf_counter()
            episode_frames = 0
            action = 0
            while not done:
                action, _, _ = agent.act(observation, deterministic=True)
                action = shield_action(environment.state, action)
                observation, _, terminated, truncated, info = environment.step(action)
                done = terminated or truncated
                total_frames += 1
                episode_frames += 1
                if total_frames % 120 == 0:
                    print(
                        f"episode {episode + 1} | frame {environment.steps:>5} | score {info['score']:>5} "
                        f"| speed {info['speed']:>5.2f} | action {action_names[action]}",
                        flush=True,
                    )
                if arguments.snapshot and total_frames >= arguments.snapshot_frames:
                    page.screenshot(path=arguments.snapshot)
                    print(f"saved {arguments.snapshot}", flush=True)
                    return
                delay = started + episode_frames / arguments.fps - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            elapsed = time.perf_counter() - started
            outcome = "crashed" if terminated else "reached the frame limit"
            print(
                f"episode {episode + 1}: {outcome} after {elapsed:.1f}s, score {info['score']}, "
                f"speed {info['speed']:.2f}",
                flush=True,
            )
            time.sleep(0.8)
    except Exception as error:
        print(f"playback stopped: {error}", flush=True)
    finally:
        environment.close()


if __name__ == "__main__":
    main()

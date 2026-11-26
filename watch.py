import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_arguments():
    parser = argparse.ArgumentParser(description="Resume T-Rex PPO training and open live windows")
    parser.add_argument("--resume", type=str, default="checkpoints/ppo_real_last.pt")
    parser.add_argument("--out", type=str, default="checkpoints/ppo_real.pt")
    parser.add_argument("--log", type=str, default="training_log.csv")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--live-out", type=str, default="checkpoints/ppo_live.pt")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--eval-max-steps", type=int, default=16_000)
    parser.add_argument("--save-history", action="store_true")
    parser.add_argument("--no-windows", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    return parser.parse_args()


def spawn_window(arguments, mode):
    command = [
        sys.executable,
        "live_windows.py",
        "--mode",
        mode,
        "--log",
        arguments.log,
        "--checkpoint",
        arguments.live_out,
    ]
    return subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def training_command(arguments):
    command = [
        sys.executable,
        "train.py",
        "--resume",
        arguments.resume,
        "--out",
        arguments.out,
        "--log",
        arguments.log,
        "--timesteps",
        str(arguments.timesteps),
        "--live-out",
        arguments.live_out,
        "--live-every",
        "1",
        "--eval-every",
        str(arguments.eval_every),
        "--eval-episodes",
        str(arguments.eval_episodes),
        "--eval-max-steps",
        str(arguments.eval_max_steps),
        "--reset-best",
    ]
    if arguments.save_history:
        command.append("--save-history")
    return command


def main():
    arguments = parse_arguments()
    os.chdir(ROOT)

    windows = []
    if not arguments.no_windows:
        for mode in ("curve", "losses", "agent"):
            windows.append(spawn_window(arguments, mode))
            time.sleep(0.4)
        print(f"opened {len(windows)} live windows", flush=True)

    if arguments.no_train:
        for window in windows:
            window.wait()
        return

    log_path = os.path.join(ROOT, "live_training.out")
    with open(log_path, "a") as log_file:
        process = subprocess.Popen(
            training_command(arguments),
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        print(f"training pid {process.pid}, output {log_path}", flush=True)
        try:
            process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            print("training stopped", flush=True)
        print("training finished, live windows stay open until closed", flush=True)

    for window in windows:
        window.wait()


if __name__ == "__main__":
    main()

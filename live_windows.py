import argparse
import csv
import os
import time
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

BACKGROUND = (14, 18, 26)
PANEL = (22, 28, 38)
GRID = (40, 48, 60)
TEXT = (226, 232, 240)
MUTED = (138, 152, 170)
BLUE = (96, 165, 250)
LIGHT_BLUE = (147, 197, 253)
ORANGE = (251, 146, 60)
GREEN = (74, 222, 128)
RED = (248, 113, 113)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Live pygame windows for T-Rex PPO training")
    parser.add_argument("--mode", choices=["curve", "losses", "agent"], required=True)
    parser.add_argument("--log", default="training_log.csv")
    parser.add_argument("--checkpoint", default="checkpoints/ppo_live.pt")
    parser.add_argument("--history", type=float, default=300_000)
    parser.add_argument("--speed-min", type=float, default=8.6)
    parser.add_argument("--speed-max", type=float, default=12.0)
    parser.add_argument("--snapshot", type=str, default=None)
    return parser.parse_args()


def read_rows(path):
    try:
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []


def number(row, key):
    value = row.get(key)
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_training(log_path):
    data = {
        "steps": [],
        "lengths": [],
        "eval_steps": [],
        "eval_lengths": [],
        "eval_scores": [],
        "loss_steps": [],
        "policy": [],
        "value": [],
        "entropy": [],
    }
    for row in read_rows(log_path):
        try:
            step = int(row["timestep"])
        except (KeyError, ValueError):
            continue
        length = number(row, "episode_length")
        if length is not None:
            data["steps"].append(step)
            data["lengths"].append(length)
        eval_length = number(row, "eval_length")
        if eval_length is not None:
            data["eval_steps"].append(step)
            data["eval_lengths"].append(eval_length)
            data["eval_scores"].append(number(row, "eval_score") or 0.0)
        value_loss = number(row, "value_loss")
        if value_loss is not None:
            data["loss_steps"].append(step)
            data["policy"].append(number(row, "policy_loss") or 0.0)
            data["value"].append(value_loss)
            data["entropy"].append(number(row, "entropy") or 0.0)
    return data


def moving_average(values, window):
    values = list(values)
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    return list(np.convolve(values, kernel, mode="valid"))


def compact(value):
    if abs(value) >= 1e9:
        return f"{value / 1e9:.1f}B"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.1f}M"
    if abs(value) >= 1e3:
        return f"{value / 1e3:.0f}k"
    return f"{value:.0f}"


def loss_tick(value):
    if value == 0:
        return "0"
    if abs(value) >= 0.01:
        return f"{value:.3f}"
    return f"{value:.1e}"


def loss_value(value):
    if value == 0:
        return "0"
    if abs(value) >= 0.001:
        return f"{value:+.4f}"
    return f"{value:+.2e}"


def map_point(rect, xlim, ylim, x, y):
    xmin, xmax = xlim
    ymin, ymax = ylim
    px = rect.left + (x - xmin) / (xmax - xmin) * rect.width
    py = rect.bottom - (y - ymin) / (ymax - ymin) * rect.height
    return float(px), float(py)


def plot_series(screen, rect, xlim, ylim, xs, ys, color, width=2, dots=False):
    if not xs or not ys:
        return
    xmin, xmax = xlim
    ymin, ymax = ylim
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    points = [map_point(rect, (xmin, xmax), (ymin, ymax), x, y) for x, y in zip(xs, ys)]
    screen.set_clip(rect)
    if len(points) >= 2:
        if width > 1:
            pygame.draw.lines(screen, color, False, points, width)
        else:
            pygame.draw.aalines(screen, color, False, points)
    else:
        pygame.draw.circle(screen, color, points[0], max(2, width))
    if dots:
        for point in points[-60:]:
            pygame.draw.circle(screen, color, point, 3)
    screen.set_clip(None)


def draw_panel(screen, rect, fonts, xlim, ylim, x_ticks=6, y_ticks=4, x_format=compact, y_format=compact):
    pygame.draw.rect(screen, PANEL, rect.inflate(4, 4))
    for index in range(x_ticks + 1):
        ratio = index / x_ticks
        x = rect.left + ratio * rect.width
        value = xlim[0] + ratio * (xlim[1] - xlim[0])
        pygame.draw.line(screen, GRID, (x, rect.top), (x, rect.bottom), 1)
        label = fonts["tiny"].render(x_format(value), True, MUTED)
        screen.blit(label, (int(x - label.get_width() / 2), rect.bottom + 5))
    for index in range(y_ticks + 1):
        ratio = index / y_ticks
        y = rect.bottom - ratio * rect.height
        value = ylim[0] + ratio * (ylim[1] - ylim[0])
        pygame.draw.line(screen, GRID, (rect.left, y), (rect.right, y), 1)
        label = fonts["tiny"].render(y_format(value), True, MUTED)
        screen.blit(label, (rect.left - label.get_width() - 8, int(y - label.get_height() / 2)))


def draw_legend(screen, font, items, x, y):
    for label, color in items:
        pygame.draw.rect(screen, color, (x, y + 7, 18, 4))
        text = font.render(label, True, MUTED)
        screen.blit(text, (x + 24, y))
        x += 24 + text.get_width() + 22


def update_speed(watch, last_step):
    now = time.time()
    samples = watch.setdefault("speed_samples", deque(maxlen=40))
    if watch.get("speed_step") != last_step:
        watch["speed_step"] = last_step
        samples.append((now, last_step))
    if len(samples) >= 2:
        first_time, first_step = samples[0]
        last_time, last_value = samples[-1]
        if last_time - first_time > 0.5:
            watch["speed"] = (last_value - first_step) / (last_time - first_time)


def open_window(size, caption):
    pygame.init()
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(caption)
    return screen, pygame.time.Clock()


def make_fonts():
    return {
        "title": pygame.font.Font(None, 38),
        "hud": pygame.font.Font(None, 28),
        "small": pygame.font.Font(None, 22),
        "tiny": pygame.font.Font(None, 18),
    }


def run_curve(arguments):
    screen, clock = open_window((980, 560), "T-Rex training - progress")
    fonts = make_fonts()
    watch = {}
    running = True
    frames = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        if not running:
            break
        data = parse_training(arguments.log)
        step_values = data["steps"]
        lengths = data["lengths"]
        last_step = step_values[-1] if step_values else 0
        watch.setdefault("session_start", last_step)
        update_speed(watch, last_step)
        session = last_step - watch["session_start"]

        screen.fill(BACKGROUND)
        title = fonts["title"].render("T-REX TRAINING - PROGRESS", True, TEXT)
        screen.blit(title, (34, 16))
        screen.blit(fonts["small"].render("PPO agent learning the Chrome Dino game", True, MUTED), (36, 50))

        hud = fonts["hud"].render(f"step {last_step:,}", True, TEXT)
        screen.blit(hud, (34, 82))
        session_text = fonts["small"].render(f"session +{session:,}", True, GREEN)
        screen.blit(session_text, (34 + hud.get_width() + 22, 88))
        speed_text = fonts["hud"].render(f"{watch.get('speed', 0.0):,.0f} steps/s", True, BLUE)
        screen.blit(speed_text, (screen.get_width() - speed_text.get_width() - 36, 82))

        last_length = lengths[-1] if lengths else 0.0
        average = float(np.mean(lengths[-20:])) if lengths else 0.0
        best_eval = max(data["eval_lengths"]) if data["eval_lengths"] else 0.0
        last_score = data["eval_scores"][-1] if data["eval_scores"] else 0.0
        stats = (
            f"episodes {len(lengths):,}   last {last_length:,.0f} frames   avg20 {average:,.0f}   "
            f"best eval {best_eval:,.0f}   eval score {last_score:,.0f}"
        )
        screen.blit(fonts["small"].render(stats, True, MUTED), (36, 112))

        plot_rect = pygame.Rect(76, 156, 868, 330)
        if step_values:
            xlim = (step_values[0], max(step_values[-1], step_values[0] + 1))
        else:
            xlim = (0.0, 1.0)
        values = list(lengths) + list(data["eval_lengths"])
        ymax = max(values) if values else 100.0
        ylim = (0.0, max(ymax * 1.08, 100.0))
        draw_panel(screen, plot_rect, fonts, xlim, ylim)

        if step_values:
            plot_series(screen, plot_rect, xlim, ylim, step_values, lengths, LIGHT_BLUE, width=1)
            smoothed = moving_average(lengths, 50)
            smooth_steps = step_values[len(step_values) - len(smoothed):]
            plot_series(screen, plot_rect, xlim, ylim, smooth_steps, smoothed, BLUE, width=3)
            if data["eval_steps"]:
                plot_series(
                    screen, plot_rect, xlim, ylim, data["eval_steps"], data["eval_lengths"], ORANGE, width=2, dots=True
                )
            pygame.draw.circle(screen, TEXT, map_point(plot_rect, xlim, ylim, step_values[-1], lengths[-1]), 4)
        else:
            waiting = fonts["hud"].render("waiting for training data...", True, MUTED)
            screen.blit(waiting, waiting.get_rect(center=plot_rect.center))

        draw_legend(
            screen,
            fonts["small"],
            (("episode", LIGHT_BLUE), ("50-run average", BLUE), ("evaluation", ORANGE)),
            76,
            508,
        )
        axis = fonts["small"].render("environment steps", True, MUTED)
        screen.blit(axis, axis.get_rect(center=(plot_rect.centerx, 532)))

        pygame.display.flip()
        frames += 1
        if arguments.snapshot and frames >= 2:
            pygame.image.save(screen, arguments.snapshot)
            break
        clock.tick(15)
    pygame.quit()


def draw_loss_panel(screen, fonts, rect, title, steps, values, color, xlim):
    label = fonts["small"].render(title, True, TEXT)
    screen.blit(label, (rect.left, rect.top - 26))
    if values:
        current = fonts["small"].render(loss_value(values[-1]), True, color)
        screen.blit(current, (rect.right - current.get_width(), rect.top - 26))
    if not values:
        draw_panel(screen, rect, fonts, xlim, (0.0, 1.0), y_format=loss_tick)
        blank = fonts["tiny"].render("no data yet", True, MUTED)
        screen.blit(blank, blank.get_rect(center=rect.center))
        return
    visible = [(x, y) for x, y in zip(steps, values) if x >= xlim[0]]
    if not visible:
        visible = list(zip(steps, values))
    xs = [pair[0] for pair in visible]
    ys = [pair[1] for pair in visible]
    low, high = min(ys), max(ys)
    span = high - low
    if span <= 1e-12:
        span = max(abs(high), 1e-6)
    ylim = (low - span * 0.15, high + span * 0.15)
    draw_panel(screen, rect, fonts, xlim, ylim, x_format=compact, y_format=loss_tick)
    smoothed = moving_average(ys, 5)
    smooth_xs = xs[len(xs) - len(smoothed):]
    plot_series(screen, rect, xlim, ylim, xs, ys, color, width=1)
    plot_series(screen, rect, xlim, ylim, smooth_xs, smoothed, color, width=2)


def run_losses(arguments):
    screen, clock = open_window((980, 640), "T-Rex training - PPO statistics")
    fonts = make_fonts()
    running = True
    frames = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        if not running:
            break
        data = parse_training(arguments.log)
        loss_steps = data["loss_steps"]
        last_step = loss_steps[-1] if loss_steps else 0
        xmax = max(float(last_step), 1.0)
        xmin = max(0.0, xmax - arguments.history)

        screen.fill(BACKGROUND)
        title = fonts["title"].render("PPO UPDATE STATISTICS", True, TEXT)
        screen.blit(title, (34, 16))
        window_text = fonts["small"].render(
            f"step {last_step:,}   showing last {compact(arguments.history)} steps", True, MUTED
        )
        screen.blit(window_text, (36, 50))
        if data["loss_steps"]:
            age = time.time() - os.path.getmtime(arguments.log) if os.path.exists(arguments.log) else 0.0
            fresh = fonts["small"].render(f"log updated {age:,.0f}s ago", True, GREEN if age < 10 else MUTED)
            screen.blit(fresh, (screen.get_width() - fresh.get_width() - 36, 50))

        panels = (
            ("policy loss", data["policy"], RED),
            ("value loss", data["value"], BLUE),
            ("entropy", data["entropy"], GREEN),
        )
        tops = (76, 264, 452)
        for top, (name, values, color) in zip(tops, panels):
            rect = pygame.Rect(96, top + 30, 846, 110)
            draw_loss_panel(screen, fonts, rect, name, loss_steps, values, color, (xmin, xmax))

        axis = fonts["small"].render("environment steps", True, MUTED)
        screen.blit(axis, axis.get_rect(center=(screen.get_width() // 2, 616)))

        pygame.display.flip()
        frames += 1
        if arguments.snapshot and frames >= 2:
            pygame.image.save(screen, arguments.snapshot)
            break
        clock.tick(10)
    pygame.quit()


def draw_agent_hud(screen, font, small, probabilities, value, metadata):
    height = 38
    top = screen.get_height() - height - 4
    panel = pygame.Surface((screen.get_width() - 20, height), pygame.SRCALPHA)
    panel.fill((12, 14, 20, 215))
    screen.blit(panel, (10, top))

    labels = ("idle", "jump", "duck")
    colors = (BLUE, ORANGE, GREEN)
    x = 22
    for index, (label, color) in enumerate(zip(labels, colors)):
        label_surface = small.render(label, True, TEXT)
        screen.blit(label_surface, (x, top + 11))
        x += label_surface.get_width() + 8
        probability = float(probabilities[index])
        pygame.draw.rect(screen, GRID, (x, top + 14, 72, 10))
        pygame.draw.rect(screen, color, (x, top + 14, int(72 * probability), 10))
        value_surface = small.render(f"{probability:.2f}", True, MUTED)
        screen.blit(value_surface, (x + 78, top + 11))
        x += 78 + value_surface.get_width() + 20

    policy_step = metadata.get("total_timesteps")
    caption = f"V(s) {value:+.2f}"
    if policy_step is not None:
        caption += f"   policy {int(policy_step):,} steps"
    caption_surface = font.render(caption, True, TEXT)
    screen.blit(caption_surface, (screen.get_width() - caption_surface.get_width() - 20, top + 9))


def run_agent(arguments):
    import torch

    from dino_env import DinoEnv, OBS_DIM, WINDOW_HEIGHT, WINDOW_WIDTH
    from ppo import PPOAgent

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("T-Rex live agent")
    font = pygame.font.Font(None, 24)
    small = pygame.font.Font(None, 19)
    environment = DinoEnv(
        render_mode="human",
        max_steps=100_000,
        randomize_start_speed=True,
        speed_min=arguments.speed_min,
        speed_max=arguments.speed_max,
    )
    observation, _ = environment.reset()
    agent = None
    agent_mtime = None
    metadata = {}
    frame = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        try:
            mtime = os.path.getmtime(arguments.checkpoint)
        except OSError:
            mtime = None
        if mtime is not None and mtime != agent_mtime:
            try:
                loaded, extra = PPOAgent.load(arguments.checkpoint, observation_dim=OBS_DIM, action_dim=3)
                loaded.model.eval()
                agent = loaded
                metadata = extra
                agent_mtime = mtime
            except Exception:
                pass

        if agent is None:
            environment.screen.fill(BACKGROUND)
            waiting = font.render("waiting for the first live checkpoint...", True, TEXT)
            environment.screen.blit(waiting, waiting.get_rect(center=environment.screen.get_rect().center))
            hint = small.render(f"watching {arguments.checkpoint}", True, MUTED)
            environment.screen.blit(hint, hint.get_rect(center=(environment.screen.get_width() // 2, environment.screen.get_height() // 2 + 28)))
            pygame.display.flip()
            pygame.time.wait(250)
            continue

        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            distribution, value = agent.model(observation_tensor)
            probabilities = distribution.probs.squeeze(0).cpu().numpy()
        action = int(np.argmax(probabilities))
        observation, _, terminated, truncated, info = environment.step(action)
        draw_agent_hud(environment.screen, font, small, probabilities, float(value.item()), metadata)
        pygame.display.flip()
        frame += 1
        if arguments.snapshot and frame >= 90:
            pygame.image.save(environment.screen, arguments.snapshot)
            pygame.quit()
            return
        if frame % 20 == 0:
            pygame.display.set_caption(
                f"T-Rex live | score {info['score']:,} | speed {info['speed']:.1f} | action {('idle', 'jump', 'duck')[action]}"
            )
        if terminated or truncated:
            outcome = "crashed" if terminated else "reached the step limit"
            print(f"episode: {outcome}, score {info['score']}, speed {info['speed']:.1f}", flush=True)
            pygame.time.wait(700)
            seed = int(time.time() * 1000) % 2_000_000_000
            observation, _ = environment.reset(seed=seed)


def main():
    arguments = parse_arguments()
    try:
        if arguments.mode == "curve":
            run_curve(arguments)
        elif arguments.mode == "losses":
            run_losses(arguments)
        else:
            run_agent(arguments)
    except SystemExit:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

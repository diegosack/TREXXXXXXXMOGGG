import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

FPS = 60
WIDTH = 600
HEIGHT = 150
GROUND_Y = 93
DINO_X = 25
DINO_STAND_WIDTH = 44
DINO_STAND_HEIGHT = 47
DINO_DUCK_WIDTH = 59
DINO_DUCK_HEIGHT = 25
GRAVITY = 0.6
INITIAL_JUMP_VELOCITY = -10.0
DROP_VELOCITY = -5.0
MAX_JUMP_HEIGHT = 30.0
MIN_JUMP_HEIGHT = 30.0
SPEED_DROP_COEFFICIENT = 3
BASE_SPEED = 6.0
MAX_SPEED = 13.0
ACCELERATION = 0.001
CLEAR_FRAMES = 180
BOTTOM_PAD = 10
MAX_STEPS = 8000
SCALE = 2
WINDOW_WIDTH = WIDTH * SCALE
WINDOW_HEIGHT = HEIGHT * SCALE + 20

ACTION_NONE = 0
ACTION_JUMP = 1
ACTION_DUCK = 2

DINO_RUNNING_BOXES = (
    (22, 0, 17, 16),
    (1, 18, 30, 9),
    (10, 35, 14, 8),
    (1, 24, 29, 5),
    (5, 30, 21, 4),
    (9, 34, 15, 4),
)
DINO_DUCKING_BOXES = ((1, 18, 55, 25),)

OBSTACLE_TYPES = ("CACTUS_SMALL", "CACTUS_LARGE", "PTERODACTYL")
OBSTACLE_CONFIG = {
    "CACTUS_SMALL": {
        "width": 17,
        "height": 35,
        "y": 105,
        "min_gap": 120,
        "min_speed": 0.0,
        "multiple_speed": 4.0,
        "boxes": ((0, 7, 5, 27), (4, 0, 6, 34), (10, 4, 7, 14)),
    },
    "CACTUS_LARGE": {
        "width": 25,
        "height": 50,
        "y": 90,
        "min_gap": 120,
        "min_speed": 0.0,
        "multiple_speed": 7.0,
        "boxes": ((0, 12, 7, 38), (8, 0, 7, 49), (13, 10, 10, 38)),
    },
    "PTERODACTYL": {
        "width": 46,
        "height": 40,
        "y": (100, 75, 50),
        "min_gap": 150,
        "min_speed": 8.5,
        "multiple_speed": 999.0,
        "boxes": ((15, 15, 16, 5), (18, 21, 24, 6), (2, 14, 4, 3), (6, 10, 4, 7), (10, 8, 6, 9)),
    },
}
OBS_DIM = 21


def obstacles_observer_features(dino_y, jump_velocity, on_ground, ducking, speed, obstacles, dino_x=DINO_X):
    ahead = sorted((obstacle for obstacle in obstacles if obstacle["x"] + obstacle["width"] > dino_x), key=lambda o: o["x"])
    nearest = ahead[0] if ahead else None
    second = ahead[1] if len(ahead) > 1 else None
    observation = np.zeros(OBS_DIM, dtype=np.float32)
    observation[0] = np.clip((GROUND_Y - dino_y) / 70.0, 0.0, 2.0)
    observation[1] = np.clip(jump_velocity / 12.0, -2.0, 2.0)
    observation[2] = 1.0 if on_ground else 0.0
    observation[3] = 1.0 if ducking else 0.0
    observation[4] = np.clip((speed - BASE_SPEED) / (MAX_SPEED - BASE_SPEED), 0.0, 2.0)

    def fill(offset, obstacle):
        if obstacle is None:
            return
        dx = max(0.0, obstacle["x"] - dino_x)
        observation[offset] = np.clip(dx / 600.0, 0.0, 2.0)
        observation[offset + 1] = np.clip(obstacle["y"] / 150.0, 0.0, 2.0)
        observation[offset + 2] = np.clip(obstacle["height"] / 60.0, 0.0, 2.0)
        time_to_collision = dx / max(speed, 0.1)
        observation[offset + 3] = np.clip(time_to_collision / 100.0, 0.0, 2.0)
        kind_index = OBSTACLE_TYPES.index(obstacle["kind"])
        observation[offset + 4 + kind_index] = 1.0
        observation[offset + 7] = np.clip(obstacle["width"] / 100.0, 0.0, 2.0)

    fill(5, nearest)
    fill(13, second)
    return observation


class DinoEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": FPS}

    def __init__(self, render_mode=None, max_steps=MAX_STEPS, randomize_start_speed=False, speed_min=BASE_SPEED, speed_max=MAX_SPEED):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.randomize_start_speed = randomize_start_speed
        self.speed_min = speed_min
        self.speed_max = speed_max
        self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.screen = None
        self.clock = None
        self.font = None
        self.type_weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self._reset_state()

    def _reset_state(self):
        self.speed = BASE_SPEED
        self.dino_y = float(GROUND_Y)
        self.jump_velocity = 0.0
        self.jumping = False
        self.speed_drop = False
        self.reached_min_height = False
        self.ducking = False
        self.jump_held = False
        self.duck_held = False
        self.distance = 0.0
        self.steps = 0
        self.runtime_frames = 0
        self.obstacles = []
        self.obstacle_history = []
        self.last_action = ACTION_NONE

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        if self.randomize_start_speed:
            self.speed = float(self.np_random.uniform(self.speed_min, self.speed_max))
        if self.render_mode == "human":
            self._render_frame()
        return self._observation(), {"score": 0, "distance": 0.0, "speed": self.speed}

    def _choose_obstacle_type(self):
        weights = np.maximum(self.type_weights, 0.0)
        if weights.sum() <= 0:
            weights = np.ones(3)
        weights = weights / weights.sum()
        for _ in range(100):
            kind = str(self.np_random.choice(OBSTACLE_TYPES, p=weights))
            config = OBSTACLE_CONFIG[kind]
            if self.speed < config["min_speed"]:
                continue
            if len(self.obstacle_history) >= 2 and self.obstacle_history[0] == kind and self.obstacle_history[1] == kind:
                continue
            return kind
        return "CACTUS_SMALL"

    def _add_obstacle(self):
        kind = self._choose_obstacle_type()
        config = OBSTACLE_CONFIG[kind]
        size = int(self.np_random.integers(1, 4))
        if size > 1 and config["multiple_speed"] > self.speed:
            size = 1
        width = config["width"] * size
        height = config["height"]
        y_values = config["y"]
        y_pos = float(y_values[int(self.np_random.integers(0, len(y_values)))]) if isinstance(y_values, tuple) else float(y_values)
        min_gap = round(width * self.speed + config["min_gap"] * 0.6)
        max_gap = round(min_gap * 1.5)
        gap = int(self.np_random.integers(min_gap, max_gap + 1))
        speed_offset = 0.0
        if kind == "PTERODACTYL":
            speed_offset = 0.8 if self.np_random.random() > 0.5 else -0.8
        boxes = list(config["boxes"])
        if size > 1:
            center = list(boxes[1])
            center[2] = width - boxes[0][2] - boxes[2][2]
            boxes[1] = tuple(center)
            side = list(boxes[2])
            side[0] = width - boxes[2][2]
            boxes[2] = tuple(side)
        self.obstacles.append(
            {
                "kind": kind,
                "x": float(WIDTH + config["width"]),
                "y": y_pos,
                "width": float(width),
                "height": float(height),
                "size": size,
                "speed_offset": speed_offset,
                "gap": gap,
                "following": False,
                "counted": False,
                "boxes": tuple(boxes),
            }
        )
        self.obstacle_history.insert(0, kind)
        if len(self.obstacle_history) > 2:
            self.obstacle_history.pop()

    def _update_horizon(self):
        if self.runtime_frames <= CLEAR_FRAMES:
            return
        if not self.obstacles:
            self._add_obstacle()
            return
        last = self.obstacles[-1]
        if not last["following"] and last["x"] + last["width"] + last["gap"] < WIDTH:
            self._add_obstacle()
            last["following"] = True

    def _move_obstacles(self):
        for obstacle in self.obstacles:
            step = int(np.floor((self.speed + obstacle["speed_offset"]) * FPS / 1000.0 * (1000.0 / FPS)))
            obstacle["x"] -= step
        self.obstacles = [obstacle for obstacle in self.obstacles if obstacle["x"] + obstacle["width"] > 0]

    def _observation(self):
        return obstacles_observer_features(self.dino_y, self.jump_velocity, not self.jumping, self.ducking, self.speed, self.obstacles)

    @staticmethod
    def _boxes_overlap(a, b):
        return a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1]

    def _collides(self):
        if not self.obstacles:
            return False
        obstacle = self.obstacles[0]
        dino_outer = (DINO_X + 1, self.dino_y + 1, DINO_STAND_WIDTH - 2, DINO_STAND_HEIGHT - 2)
        obstacle_outer = (obstacle["x"] + 1, obstacle["y"] + 1, obstacle["width"] - 2, obstacle["height"] - 2)
        if not self._boxes_overlap(dino_outer, obstacle_outer):
            return False
        dino_boxes = DINO_DUCKING_BOXES if self.ducking else DINO_RUNNING_BOXES
        for dino_box in dino_boxes:
            adjusted_dino = (
                dino_box[0] + dino_outer[0],
                dino_box[1] + dino_outer[1],
                dino_box[2],
                dino_box[3],
            )
            for obstacle_box in obstacle["boxes"]:
                adjusted_obstacle = (
                    obstacle_box[0] + obstacle_outer[0],
                    obstacle_box[1] + obstacle_outer[1],
                    obstacle_box[2],
                    obstacle_box[3],
                )
                if self._boxes_overlap(adjusted_dino, adjusted_obstacle):
                    return True
        return False

    def step(self, action):
        action = int(action)
        self.last_action = action
        self.steps += 1
        self.runtime_frames += 1
        was_on_ground = not self.jumping
        was_ducking = self.ducking
        nearest_dx = 1000.0
        ahead = sorted((obstacle for obstacle in self.obstacles if obstacle["x"] + obstacle["width"] > DINO_X), key=lambda o: o["x"])
        if ahead:
            nearest_dx = max(0.0, ahead[0]["x"] - DINO_X)

        jump_pressed = action == ACTION_JUMP and not self.jump_held
        duck_pressed = action == ACTION_DUCK and not self.duck_held

        if action == ACTION_JUMP:
            if jump_pressed:
                if self.ducking:
                    self.ducking = False
                    self.duck_held = False
                    self.speed_drop = False
                if not self.jumping:
                    self.jumping = True
                    self.reached_min_height = False
                    self.speed_drop = False
                    self.jump_velocity = INITIAL_JUMP_VELOCITY - self.speed / 10.0
            self.jump_held = True
        else:
            if self.jump_held:
                self.jump_held = False
                if self.jumping and self.reached_min_height and self.jump_velocity < DROP_VELOCITY:
                    self.jump_velocity = DROP_VELOCITY

        if action == ACTION_DUCK:
            if duck_pressed:
                if self.jumping:
                    self.speed_drop = True
                    self.jump_velocity = 1.0
                elif not self.ducking:
                    self.ducking = True
            self.duck_held = True
        else:
            if self.duck_held:
                self.duck_held = False
                self.speed_drop = False
                self.ducking = False

        if self.jumping:
            multiplier = SPEED_DROP_COEFFICIENT if self.speed_drop else 1
            self.dino_y += round(self.jump_velocity * multiplier)
            self.jump_velocity += GRAVITY
            if self.dino_y < GROUND_Y - MIN_JUMP_HEIGHT or self.speed_drop:
                self.reached_min_height = True
            if self.dino_y < MAX_JUMP_HEIGHT or self.speed_drop:
                if self.reached_min_height and self.jump_velocity < DROP_VELOCITY:
                    self.jump_velocity = DROP_VELOCITY
            if self.dino_y >= GROUND_Y:
                self.dino_y = float(GROUND_Y)
                self.jump_velocity = 0.0
                self.jumping = False
                self.ducking = False
                self.speed_drop = False
                self.reached_min_height = False

        self._move_obstacles()
        self._update_horizon()

        reward = 0.01
        for obstacle in self.obstacles:
            if not obstacle["counted"] and obstacle["x"] + obstacle["width"] < DINO_X:
                obstacle["counted"] = True
                reward += 0.1
        if jump_pressed and not was_on_ground:
            reward -= 0.02
        if jump_pressed and was_ducking:
            reward -= 0.03
        if jump_pressed and nearest_dx < 1000.0 and nearest_dx / max(self.speed, 0.1) > 42.0:
            reward -= 0.02
        if duck_pressed and not was_on_ground and nearest_dx < 300.0:
            reward -= 0.01

        crashed = self._collides()
        if crashed:
            reward = -1.0
        else:
            self.distance += self.speed
            if self.speed < MAX_SPEED:
                self.speed = min(MAX_SPEED, self.speed + ACCELERATION)

        terminated = crashed
        truncated = self.steps >= self.max_steps
        score = int(round(self.distance * 0.025))
        info = {
            "score": score,
            "distance": self.distance,
            "speed": self.speed,
            "crashed": crashed,
            "action": action,
        }
        if self.render_mode == "human":
            self._render_frame()
        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            raise RuntimeError("render() called without a render mode")
        self._init_render()
        self._render_frame()
        if self.render_mode == "rgb_array":
            frame = pygame.surfarray.array3d(self.screen)
            return np.transpose(frame, (1, 0, 2))
        return None

    def _init_render(self):
        if self.screen is not None:
            return
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("T-Rex Runner - PPO agent")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)

    def _render_frame(self):
        self._init_render()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit(0)
        self.screen.fill((247, 247, 247))
        ground_screen = 140 * SCALE
        pygame.draw.line(self.screen, (80, 80, 80), (0, ground_screen), (WINDOW_WIDTH, ground_screen), 2)
        offset = int(self.distance * SCALE) % 40
        for x in range(-40, WINDOW_WIDTH + 40, 40):
            pygame.draw.line(self.screen, (190, 190, 190), (x - offset, ground_screen + 6), (x - offset + 18, ground_screen + 6), 1)

        dino_screen_top = int(self.dino_y * SCALE)
        body_color = (60, 60, 60)
        if self.ducking:
            duck_top = ground_screen - DINO_DUCK_HEIGHT * SCALE
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 8, duck_top + 8, 82, 22))
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 82, duck_top + 2, 26, 20))
        else:
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 16, dino_screen_top + 20, 34, 54))
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 40, dino_screen_top + 4, 28, 30))
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 2, dino_screen_top + 30, 18, 14))
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 20, ground_screen - 20, 10, 20))
            pygame.draw.rect(self.screen, body_color, (DINO_X * SCALE + 38, ground_screen - 20, 10, 20))
        pygame.draw.rect(self.screen, (247, 247, 247), (DINO_X * SCALE + 62, dino_screen_top + (12 if self.ducking else 10), 5, 5))

        for obstacle in self.obstacles:
            x = int(obstacle["x"] * SCALE)
            top = int(obstacle["y"] * SCALE)
            width = int(obstacle["width"] * SCALE)
            height = int(obstacle["height"] * SCALE)
            if obstacle["kind"] == "PTERODACTYL":
                pygame.draw.rect(self.screen, (70, 70, 80), (x + 24, top + 18, 34, 16))
                pygame.draw.polygon(self.screen, (70, 70, 80), [(x + 20, top + 20), (x, top + 4), (x + 26, top + 12)])
                pygame.draw.polygon(self.screen, (70, 70, 80), [(x + 46, top + 20), (x + 78, top + 4), (x + 54, top + 14)])
            else:
                pygame.draw.rect(self.screen, (40, 130, 60), (x + 6, top, width - 12, height))
                for branch in range(max(1, obstacle["size"])):
                    branch_x = x + branch * int(OBSTACLE_CONFIG[obstacle["kind"]]["width"] * SCALE)
                    pygame.draw.rect(self.screen, (40, 130, 60), (branch_x + 2, top + height // 3, 10, height // 2))
                    pygame.draw.rect(self.screen, (40, 130, 60), (branch_x + 6, top + 2, 8, height))

        pygame.draw.rect(self.screen, (247, 247, 247), (0, 0, WINDOW_WIDTH, 24))
        text = self.font.render(
            f"score {int(round(self.distance * 0.025)):05d}   speed {self.speed:4.1f}   "
            f"action {('IDLE', 'JUMP', 'DUCK')[self.last_action]}",
            True,
            (40, 40, 40),
        )
        self.screen.blit(text, (10, 4))
        pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None
            self.font = None

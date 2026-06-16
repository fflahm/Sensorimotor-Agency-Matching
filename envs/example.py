import numpy as np
import random
from PIL import Image, ImageDraw

from envs.base_env import BaseEnv

class Simple2DEnv(BaseEnv):
    def __init__(self, seed):
        random.seed(seed)
        np.random.seed(seed)

        self.grid_size = 5
        self.num_agents = 2

        self.agent_names = [f"agent_{i}" for i in range(self.num_agents)]
        self.colors = ["red", "blue"]

        self.player_name = random.choice(self.agent_names)

        self.action_space = [
            "move up",
            "move down",
            "move left",
            "move right"
        ]

        self._init_agents()

    # ------------------------
    # Initialization
    # ------------------------
    def _init_agents(self):
        self.agents = {}
        positions = random.sample(
            [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)],
            self.num_agents
        )

        for i, name in enumerate(self.agent_names):
            self.agents[name] = {
                "pos": np.array(positions[i]),
                "desc": f"the {self.colors[i]} square",
                "color": self.colors[i],
                "status": "normal"
            }

    # ------------------------
    # BaseEnv API
    # ------------------------
    def _get_parameters(self):
        return {
            "env_name": "example",
            "scene_name": "grid",
            "player_name": self.player_name,
            "agents": {
                name: {"desc": self.agents[name]["desc"]}
                for name in self.agents
            },
            "player_action_space_text": self.action_space,
            "full_action_space_text": self.action_space,
        }

    def _reset(self):
        return self._render(), self._get_state()

    def _step(self, action_dict):
        if self.player_name not in action_dict:
            raise ValueError("Missing player action")

        action = action_dict[self.player_name]

        move_map = {
            "move up": np.array([0, 1]),
            "move down": np.array([0, -1]),
            "move left": np.array([-1, 0]),
            "move right": np.array([1, 0]),
        }

        if action not in move_map:
            raise ValueError(f"Unknown action: {action}")

        move = move_map[action]

        agent = self.agents[self.player_name]
        new_pos = agent["pos"] + move

        new_pos = np.clip(new_pos, 0, self.grid_size - 1)

        if np.array_equal(new_pos, agent["pos"]):
            agent["status"] = "wall"
        else:
            agent["status"] = "normal"

        agent["pos"] = new_pos

        return self._render(), self._get_state()

    def close(self):
        pass

    # ------------------------
    # Internal utils
    # ------------------------
    def _get_state(self):
        return {
            "feedback": self.agents[self.player_name]["status"],
            "done": False
        }

    def _render(self):
        img_size = 128
        cell = img_size // self.grid_size

        img = Image.new("RGB", (img_size, img_size), "white")
        draw = ImageDraw.Draw(img)

        for agent in self.agents.values():
            x, y = agent["pos"]
            x0 = x * cell
            y0 = (self.grid_size - 1 - y) * cell

            draw.rectangle(
                [x0, y0, x0 + cell, y0 + cell],
                fill=agent["color"]
            )

        return np.array(img, dtype=np.uint8)
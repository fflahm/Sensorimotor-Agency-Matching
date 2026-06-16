import os
from PIL import Image
import numpy as np
import itertools
import random
import copy
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

from envs.base_env import BaseEnv

COLLISION_REGISTRY = {
    "hard": "_collision_hard",
    "order": "_collision_order",
    "repel": "_collision_repel"
}

STRATEGY_REGISTRY = {
    "rand_full": "_strategy_rand_full",
    "rand_player": "_strategy_rand_player",
    "attack": "_strategy_attack",
    "imitate": "_strategy_imitate"
}

ACTION_REGISTRY = {
    "move right (x+)": ("move", [1.0, 0.0]),
    "move left (x-)": ("move", [-1.0, 0.0]),
    "move up (y+)": ("move", [0.0, 1.0]),
    "move down (y-)": ("move", [0.0, -1.0]),
    "rotate counterclockwise 45°": ("rot", 45),
    "rotate clockwise 45°": ("rot", -45),
    "flip horizontally": ("flip",),
    "move forward along your current facing direction": ("move", [1.0, 0.0])
}

SPACE_REGISTRY = {
    "translation": ["move right (x+)", "move left (x-)", "move up (y+)", "move down (y-)"],
    "rotation_forward": ["move forward along your current facing direction", "rotate counterclockwise 45°", "rotate clockwise 45°"],
    "flip_forward": ["move forward along your current facing direction", "flip horizontally", "move up (y+)", "move down (y-)"]
}

COLOR_PALETTE = ["red", "orange", "yellow", "green", "blue", "purple"]

class MultiAgent2DEnv(BaseEnv):
    def __init__(self, configs, seed):
        self.seed = seed
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Scene
        self.world_size = configs.get("world_size", 10.0)

        self.scene_name = configs["id"]
        self.home_dir = configs["dir"]
        agent_configs_full = configs["agents"]

        if configs["background"]:
            self.bg_path = os.path.join(self.home_dir, configs["background"]["texture"])
        else:
            self.bg_path = None

        if agent_configs_full is not None:
            self.num_agents = min(configs["num_agents"], len(agent_configs_full))
            self.agent_configs = random.sample(agent_configs_full, self.num_agents)
        else:
            self.num_agents = configs["num_agents"]
            self._generate_random_agent_configs()

        self.divide_index = configs.get("divide_index", 2)
        if self.num_agents > self.divide_index**2:
            raise ValueError(f"Too many agents: {self.num_agents} > {self.divide_index} * {self.divide_index}")
        
        # Physics
        self.collision_mode = configs["collision_mode"]
        if self.collision_mode in COLLISION_REGISTRY:
            fn_name = COLLISION_REGISTRY[self.collision_mode]
            self.collision_handler = getattr(self, fn_name)
        else:
            raise ValueError(f"Unknown collision mode: {self.collision_mode}")

        self.wall_mode = configs["wall_mode"]
        if not self.wall_mode in ["hard", "through"]:
            raise ValueError(f"Unknown wall mode: {self.wall_mode}")
        
        self.strategy_space = configs["strategy_space"]

        self.speed = configs["speed"]

        self.player_action_space_type = configs["action_space"]
        self.player_action_space_text = SPACE_REGISTRY[self.player_action_space_type]
        self.player_action_space = [ACTION_REGISTRY[action] for action in self.player_action_space_text]

        self._init_agents()
        self._init_render()

    def _generate_random_agent_configs(self):
        self.agent_configs = []

        size_options = ["small", "big"]
        shape_options = ["square", "circle", "triangle"]
        color_options = COLOR_PALETTE

        all_combinations = list(itertools.product(size_options, color_options, shape_options))

        if self.num_agents > len(all_combinations):
            raise ValueError(f"Too many agents: {self.num_agents} > {len(all_combinations)}")

        selected = random.sample(all_combinations, self.num_agents)

        for i, (size_desc, color, shape) in enumerate(selected):
            size = 1.0 if size_desc == "small" else 2.0

            cfg = {
                "id": f"agent_{i}",
                "description": f"the {size_desc} {color} {shape}",
                "appearance": {
                    "type": "primitive",
                    "render": {
                        "shape": shape,
                        "size": size,
                        "color": color
                    },
                    "physics": {
                        "collision_shape": "box",
                        "size": size
                    }
                }
            }
            self.agent_configs.append(cfg)        

    # Init agents: name, pos, physics, vision
    def _init_agents(self):
        self.player_name = random.choice([cfg["id"] for cfg in self.agent_configs])
        # print(f"Corrent player: {self.player_name}")

        self.agents = {}

        # To cells
        cell_size = self.world_size / self.divide_index
        cells = []
        for i in range(self.divide_index):
            for j in range(self.divide_index):
                x_min = i * cell_size
                x_max = (i + 1) * cell_size
                y_min = j * cell_size
                y_max = (j + 1) * cell_size
                cells.append((x_min, x_max, y_min, y_max))
        random.shuffle(cells)
        assigned_cells = cells[:self.num_agents]

        for idx, cfg in enumerate(self.agent_configs):
            name = cfg["id"]
            appearance = cfg["appearance"]

            # Random init pos in assigned cell
            size = appearance["physics"]["size"] # size for collision box
            x_min, x_max, y_min, y_max = assigned_cells[idx]
            margin = size * 0.5
            pos = np.array([
                random.uniform(x_min + margin, x_max - margin),
                random.uniform(y_min + margin, y_max - margin)
            ])

            agent = {
                "pos": pos,
                "init_pos": pos.copy(),
                "size": size,  # Uniform collision size
                "status": "normal",
                "type": appearance["type"],
                "desc": cfg["description"]
            }

            # Vison
            render = appearance["render"]

            if appearance["type"] == "primitive":
                agent["shape"] = render["shape"]
                agent["render_size"] = render["size"] # size for rendering
                agent["color"] = render["color"]
                agent["rot"] = render.get("rotation", 0) # Degree
                agent["flip"] = render.get("flip", 0) # Bool

            elif appearance["type"] == "texture":
                agent["shape"] = "texture"
                agent["render_size"] = render["size"]
                agent["texture_path"] = os.path.join(self.home_dir, render["texture"])
                agent["rot"] = render.get("rotation", 0) # Degree
                agent["flip"] = render.get("flip", 0) # Bool

                # Pre-load image
                img = Image.open(agent["texture_path"]).convert("RGBA")
                agent["texture_img"] = img

            if name != self.player_name:
                if "default_strategy" in cfg:
                    strategy_type = cfg["default_strategy"]
                else:
                    strategy_type = random.choice(self.strategy_space)
                fn_name = STRATEGY_REGISTRY[strategy_type]
                agent["strategy_type"] = strategy_type
                agent["strategy"] = getattr(self, fn_name)
                # print(f"{name}: {strategy_type}")
            else:
                agent["strategy_type"] = None
                agent["strategy"] = None
            self.agents[name] = agent

        if self.bg_path:
            self.bg_img = Image.open(self.bg_path).convert("RGBA")
            self.bg_img = np.array(self.bg_img)
        else:
            self.bg_img = None
        return

    def _get_parameters(self):
        return {
            "env_name": "2d",
            "seed": self.seed,
            "world_size": self.world_size,
            "scene_name": self.scene_name,
            "num_agents": self.num_agents,
            "divide_index": self.divide_index,
            "collision_mode": self.collision_mode,
            "wall_mode": self.wall_mode,
            "strategy_space": self.strategy_space,
            "speed": self.speed,
            "player_name": self.player_name,
            "player_action_space_type": self.player_action_space_type,
            "player_action_space_text": self.player_action_space_text,
            "full_action_space_text": list(ACTION_REGISTRY.keys()),
            "agents": {name: {"desc": self.agents[name]["desc"],
                              "init_pos": self.agents[name]["init_pos"].tolist(),
                              "strategy_type": self.agents[name]["strategy_type"]} for name in self.agents},
        } # "agents" in parameters: static and random parts for they are necessary

    def _reset(self):
        return self._render(), self._get_state()

    def _refresh_agent_statuses(self):
        for agent in self.agents.values():
            agent["status"] = "normal"

    # Step
    def _step(self, action):
        if self.player_name not in action:
            raise ValueError("Player action not given")
        self.action = action

        proposed = {}

        self._refresh_agent_statuses()
        # Calculate proposal
        for name, agent in self.agents.items():
            if name in action: # action中输入的动作比strategy优先级高
                act_agent = action[name]
            else:
                act_agent = agent["strategy"](name)
            
            if isinstance(act_agent, str):
                if act_agent in ACTION_REGISTRY:
                    act_agent = ACTION_REGISTRY[act_agent]
                else:
                    raise ValueError(f"Unknown action string: {act_agent}")

            if act_agent[0] == "move":
                move = np.array(act_agent[1])
                if agent["flip"]:
                    move[0] = - move[0]
                world_move = self._local_to_world(move, agent["rot"])
                new_pos = agent["pos"] + world_move * self.speed
            elif act_agent[0] == "rot":
                agent["rot"] += act_agent[1] # 由于旋转不影响碰撞，可以直接更新
                new_pos = agent["pos"]
            elif act_agent[0] == "flip":
                agent["flip"] = 1 - agent["flip"]
                new_pos = agent["pos"]
            else:
                raise ValueError(f"Unknown action type: {act_agent[0]}")
                
            size = self.agents[name]["size"]
            x_min = size / 2.0
            x_max = self.world_size - size / 2.0
            if self.wall_mode == "hard":
                clipped = np.clip(new_pos, x_min, x_max)
                if not np.allclose(clipped, new_pos):
                    agent["status"] = "wall"
                new_pos = clipped
            elif self.wall_mode == "through":
                span = x_max - x_min
                wrapped = (new_pos - x_min) % span + x_min
                if not np.allclose(wrapped, new_pos):
                    agent["status"] = "wrap"
                new_pos = wrapped
            proposed[name] = new_pos

        final_pos = self.collision_handler(proposed)

        # Update
        for name in self.agents:
            self.agents[name]["pos"] = final_pos[name]

        return self._render(), self._get_state()

    # Collision
    # hard mode: if two agents collide, both are rejected and stay at original positions
    def _collision_hard(self, proposed):
        final_pos = {}

        for name1, pos1 in proposed.items():
            collide = False
            for name2, pos2 in proposed.items():
                if name1 == name2:
                    continue
                if self._aabb_overlap(
                    pos1, self.agents[name1]["size"],
                    pos2, self.agents[name2]["size"]
                ):
                    collide = True
                    break

            if not collide:
                final_pos[name1] = pos1
            else:
                final_pos[name1] = self.agents[name1]["pos"]
                self.agents[name1]["status"] = "collide"

        return final_pos

    # order mode: if two agents collide, the one with higher priority (randomly assigned each step) moves and the other is rejected
    def _collision_order(self, proposed):
        names = list(proposed.keys())
        random.shuffle(names)  # Random order

        final_pos = {}

        for i, name1 in enumerate(names):
            pos1 = proposed[name1]
            collide = False
            # Only compare with higher orders
            for j in range(i):
                name2 = names[j]
                pos2 = final_pos[name2]

                if self._aabb_overlap(
                    pos1, self.agents[name1]["size"],
                    pos2, self.agents[name2]["size"]
                ):
                    collide = True
                    break

            if not collide:
                final_pos[name1] = pos1
            else:
                final_pos[name1] = self.agents[name1]["pos"]
                self.agents[name1]["status"] = "collide"

        return final_pos

    # repel mode: if two agents collide, both are pushed away from each other along the line connecting their centers
    def _collision_repel(self, proposed):
        final_pos = proposed.copy()

        names = list(proposed.keys())

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                n1, n2 = names[i], names[j]
                p1, p2 = final_pos[n1], final_pos[n2]

                if self._aabb_overlap(
                    p1, self.agents[n1]["size"],
                    p2, self.agents[n2]["size"]
                ):
                    direction = p1 - p2
                    norm = np.linalg.norm(direction)
                    if norm > 1e-8:
                        direction = direction / norm
                    else:
                        direction = np.zeros_like(direction)
                    overlap = 0.5

                    final_pos[n1] = p1 + direction * overlap
                    self.agents[n1]["status"] = "collide"
                    final_pos[n2] = p2 - direction * overlap
                    self.agents[n2]["status"] = "collide"

        return final_pos

    def _aabb_overlap(self, p1, s1, p2, s2):
        return (
            abs(p1[0] - p2[0]) < (s1 + s2) / 2 and
            abs(p1[1] - p2[1]) < (s1 + s2) / 2
        )
    
    def _local_to_world(self, local_vec, rot_deg):
        theta = np.deg2rad(rot_deg)
        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])
        world_vec = R @ local_vec
        return world_vec

    # Strategy
    def _strategy_rand_full(self, name=None):
        action_type = random.choice(["move", "rot", "flip"])
        if action_type == "move": # Return a random direction vect
            theta = random.uniform(0, 2*np.pi)
            move = np.array([
                np.cos(theta),
                np.sin(theta)
            ])
            return (action_type, move)
        elif action_type == "rot":
            rot = random.uniform(0, 360)
            return (action_type, rot)
        else:
            return (action_type,)

    def _strategy_rand_player(self, name=None):
        return random.choice(self.player_action_space)

    def _strategy_attack(self, name): # Move towards player
        player_pos = self.agents[self.player_name]["pos"].copy()
        agent_pos = self.agents[name]["pos"].copy()
        vec = player_pos - agent_pos
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            move = vec / norm
        else:
            move = np.zeros_like(vec)
        return ("move", move)

    def _strategy_imitate(self, name=None):
        return copy.deepcopy(self.action[self.player_name])

    # State
    def _get_state(self):
        agent_states = [
            {
                "name": name,
                "pos": agent["pos"].copy(),
                "rot": agent["rot"],
                "flip": agent["flip"],
                "status": agent["status"],
            }
            for name, agent in self.agents.items()
        ]
        return {"done": False,
                "feedback": self.agents[self.player_name]["status"],
                "agents": agent_states}

    # Render
    def _init_render(self):
        self.fig, self.ax = plt.subplots(figsize=(5, 5), dpi=100) # 500x500
        self.ax.set_xlim(0, self.world_size)
        self.ax.set_ylim(0, self.world_size)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        # plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set_position([0, 0, 1, 1])

    def _render(self):
        self.ax.clear()
        self.ax.set_xlim(0, self.world_size)
        self.ax.set_ylim(0, self.world_size)
        self.ax.set_aspect('equal')
        self.ax.axis('off')

        if self.bg_img is not None:
            self.ax.imshow(
                self.bg_img,
                extent=(
                    0, self.world_size,
                    0, self.world_size
                )
            )    

        for agent in self.agents.values():
            x, y = agent["pos"]

            # primitive
            if agent["type"] == "primitive":
                size = agent["render_size"]

                if agent["shape"] == "square":
                    patch = Rectangle(
                        (x - size/2, y - size/2),
                        size, size,
                        color=agent["color"]
                    )
                elif agent["shape"] == "circle":
                    patch = Circle(
                        (x, y),
                        size / 2,
                        color=agent["color"]
                    )
                elif agent["shape"] == "triangle":
                    r = size / np.sqrt(3)
                    points = [
                        (x, y + r),
                        (x - size / 2, y - r / 2),
                        (x + size / 2, y - r / 2)
                    ]
                    patch = Polygon(points, color=agent["color"])                    

                self.ax.add_patch(patch)

            # texture
            elif agent["type"] == "texture":
                img = agent["texture_img"]
                W, H = img.size
                if agent["flip"]:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                img = img.rotate(agent["rot"], expand=True)
                W_rot, H_rot = img.size
                w, h = agent["render_size"]

                w = W_rot / W * w
                h = H_rot / H * h
                self.ax.imshow(
                    img,
                    extent=(
                        x - w/2, x + w/2,
                        y - h/2, y + h/2
                    )
                )

            else:
                raise ValueError("Unknown type")

        self.fig.canvas.draw()
        # plt.pause(0.01)
        img = np.asarray(self.fig.canvas.buffer_rgba())
        return img[:, :, :3].copy()
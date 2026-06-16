import numpy as np
import random
import copy

from absl import flags

from pysc2.lib.units import Neutral, Protoss, Terran, Zerg
from pysc2 import maps
from pysc2 import run_configs
from pysc2.lib import protocol

from s2clientprotocol import common_pb2 as sc_common
from s2clientprotocol import sc2api_pb2 as sc_pb
from s2clientprotocol import raw_pb2 as r_pb
from s2clientprotocol import debug_pb2 as d_pb

from envs.base_env import BaseEnv

UNIT_REGISTRY = {
    "zealot": Protoss.Zealot,
    "immortal": Protoss.Immortal,
    "colossus": Protoss.Colossus,
    "marine": Terran.Marine,
    "marauder": Terran.Marauder,
    "siegetank": Terran.SiegeTank, # Terran.SiegeTankSieged
    "thor": Terran.Thor,
    "zergling": Zerg.Zergling,
    "hydralisk": Zerg.Hydralisk,
    "queen": Zerg.Queen,
    "ultralisk": Zerg.Ultralisk
}

STRATEGY_REGISTRY = {
    "rand": "_strategy_rand",
    "imitate": "_strategy_imitate"
}

ACTION_REGISTRY = {
    "move east (x+)": ("move", [1.0, 0.0]),
    "move west (x-)": ("move", [-1.0, 0.0]),
    "move north (y+)": ("move", [0.0, 1.0]),
    "move south (y-)": ("move", [0.0, -1.0]),
    # "attack towards east (x+)": ("attack", [1.0, 0.0]),
    # "attack towards west (x-)": ("attack", [-1.0, 0.0]),
    # "attack towards north (y+)": ("attack", [0.0, 1.0]),
    # "attack towards south (y-)": ("attack", [0.0, -1.0]),
    "attack nearest enemy": ("attack",),
    "hold position": ("hold",)
}

SPACE_REGISTRY = {
    "move_and_hold": ["move east (x+)", "move west (x-)", "move north (y+)", "move south (y-)", "hold position"],
    "move_and_attack": ["move east (x+)", "move west (x-)", "move north (y+)", "move south (y-)", "attack nearest enemy"]
}

SC2_ACTIONS = {
    "move": 16,  # target: PointOrUnit
    "attack": 23,  # target: PointOrUnit
    "hold": 18,  # target: None
    "heal": 386,  # Unit
}

class StarCraft2Env(BaseEnv):
    def __init__(self, configs, seed):
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        
        self.scene_name = configs["id"]
        self.map_path = configs["map_path"]
        agent_configs_full = configs["agents"]
        self.num_agents = min(configs["num_agents"], len(agent_configs_full))
        self.agent_configs = random.sample(agent_configs_full, self.num_agents)

        self.strategy_space = configs["strategy_space"]

        self.player_action_space_type = configs["action_space"]
        self.player_action_space_text = SPACE_REGISTRY[self.player_action_space_type]
        self.player_action_space = [ACTION_REGISTRY[action] for action in self.player_action_space_text]

        self.len_step = configs.get("len_step", 10)

        self._init_game()
        self._init_agents()
        self._init_camera()
        
    def _init_game(self):
        # Start controller
        flags.FLAGS([""])
        _run_config = run_configs.get(version=None)
        res = sc_common.Size2DI(x=1024, y=1024)
        interface_options = sc_pb.InterfaceOptions(
            raw=True, # for controller.observe().observation.raw_data
            score=False,
            render=sc_pb.SpatialCameraSetup(
                resolution=res
            )
        )
        self.sc2_proc = _run_config.start(window_size=(4, 4), want_rgb=True) # for controller.observe().render_data
        self.controller = self.sc2_proc.controller

        # Create game
        create = sc_pb.RequestCreateGame(
            local_map=sc_pb.LocalMap(
                map_path=self.map_path,
                map_data=_run_config.map_data(self.map_path),
            ),
            realtime=False,
            random_seed=self.seed,
        )

        # Add players
        create.player_setup.add(type=sc_pb.Participant) # owner 1: for all agents controlled by assigning actions (player or npc with strategy)
        create.player_setup.add( # owner 2: for all agents controlled by built-in AI
            type=sc_pb.Computer,
            race=sc_common.Random,
            difficulty=sc_pb.Hard,
        )

        self.controller.create_game(create)
        game = sc_pb.RequestJoinGame(
            race=sc_common.Random, options=interface_options
        )
        self.controller.join_game(game)

        # Info
        game_info = self.controller.game_info()
        map_info = game_info.start_raw
        self.map_size = map_info.map_size
        if not (self.map_size.x == 32 and self.map_size.y == 32):
            raise ValueError(f"Map should be fixed to 32 x 32, get {self.map_size.x} x {self.map_size.y}")

    def _init_agents(self):
        self.player_name = random.choice([cfg["id"] for cfg in self.agent_configs])
        # self.player_name = "hydralisk"
        # print(f"Corrent player: {self.player_name}")

        self.agents = {}
        debug_command = []

        for cfg in self.agent_configs:
            # Record agent info
            name = cfg["id"]
            agent = {
                "init_pos": [np.random.uniform(12, 22),
                            np.random.uniform(10, 22)],
                "status": "normal",
                "desc": cfg["description"],
            }

            if name != self.player_name and self.strategy_space is not None:
                strategy_type = random.choice(self.strategy_space)
                if strategy_type is not None:
                    fn_name = STRATEGY_REGISTRY[strategy_type]
                    agent["strategy_type"] = strategy_type
                    agent["strategy"] = getattr(self, fn_name)
                    agent["owner"] = 1
                else:
                    agent["strategy_type"] = None
                    agent["strategy"] = None
                    agent["owner"] = 2 # default ai
                # print(f"{name}: {strategy_type}")
            elif name == self.player_name:
                agent["strategy_type"] = None
                agent["strategy"] = None
                agent["owner"] = 1
            else:
                agent["strategy_type"] = None
                agent["strategy"] = None
                agent["owner"] = 2 # default ai

            self.agents[name] = agent

            # Create unit for agent
            debug_command.append(self._debug_create_unit(name, agent["owner"],
                                agent["init_pos"][0], agent["init_pos"][1]))
        
        self.controller.debug(debug_command)
    
    def _init_camera(self):
        req = sc_pb.RequestAction(actions=[self._action_move_camera(16, 16)])
        self.controller.actions(req)

    def _get_parameters(self):
        return {
            "env_name": "sc2",
            "seed": self.seed,
            "scene_name": self.scene_name,
            "map_path": self.map_path,
            "num_agents": self.num_agents,
            "strategy_space": self.strategy_space,
            "player_name": self.player_name,
            "player_action_space_type": self.player_action_space_type,
            "player_action_space_text": self.player_action_space_text,
            "full_action_space_text": list(ACTION_REGISTRY.keys()),
            "len_step": self.len_step,
            "agents": {name: {"desc": self.agents[name]["desc"],
                              "init_pos": self.agents[name]["init_pos"],
                              "strategy_type": self.agents[name]["strategy_type"]} for name in self.agents},
        }

    def _reset(self):
        for i in range(100):
            self.controller.step(1)
            self._update_obs()
            if self._check_all_units_exist():
                break
        
        # if self._check_all_units_exist():
        #     print(f"{self.num_agents} units created after {i+1} steps")
        # else:
        if not self._check_all_units_exist():
            raise ValueError(f"Creation failed after {i+1} steps")

        self._update_units()
        # self._update_statuses()
        self._lock_hp()
        return self._get_rgb(), self._get_state()

    # State and observation
    def _update_obs(self):
        self.obs = self.controller.observe()

    def _get_units(self):
        return [u for u in self.obs.observation.raw_data.units if u.unit_type in UNIT_REGISTRY.values() or u.unit_type == Terran.SiegeTankSieged]

    def _check_all_units_exist(self):
        return len(self._get_units()) == self.num_agents

    def _update_units(self):
        units = self._get_units()
        debug_command = []
        for agent_name in self.agents:
            agent_unit = [u for u in units if UNIT_REGISTRY[agent_name] == u.unit_type or (agent_name == "siegetank" and u.unit_type == Terran.SiegeTankSieged)]
            if len(agent_unit) > 1:
                raise ValueError(f"Agent {agent_name} finds {len(agent_unit)} matched units")
            if len(agent_unit) == 0: # rebirth
                debug_command.append(self._debug_create_unit(agent_name, self.agents[agent_name]["owner"],
                    self.agents[agent_name]["init_pos"][0], self.agents[agent_name]["init_pos"][1]))
                self.agents[agent_name]["status"] = "rebirth"
                # print(f"rebirth {agent_name}")
                continue

            agent_unit = agent_unit[0]
            self.agents[agent_name]["unit"] = agent_unit

            if self._if_unit_has_shield(agent_unit) and agent_unit.shield < agent_unit.shield_max - 1e-8:
                self.agents[agent_name]["status"] = "hurt"
            elif not self._if_unit_has_shield(agent_unit) and agent_unit.health < agent_unit.health_max - 1e-8:
                self.agents[agent_name]["status"] = "hurt"
            else:
                self.agents[agent_name]["status"] = "normal"
        
        if debug_command:
            self.controller.debug(debug_command)
    # def _update_units(self):
    #     if not self._check_all_units_exist():
    #         raise ValueError(f"Unmatched units and agents: {len(self._get_units())} vs {self.num_agents}")

    #     for u in self._get_units():
    #         agent_name = [name for name in self.agents if UNIT_REGISTRY[name] == u.unit_type]
    #         if len(agent_name) != 1:
    #             raise ValueError(f"Unit {u.unit_type} find {len(agent_name)} matched agents")
    #         self.agents[agent_name[0]]["unit"] = u

    def _if_unit_has_shield(self, unit):
        return unit.shield_max > 1e-8

    # def _update_statuses(self):
    #     for agent in self.agents.values():
    #         unit = agent["unit"]
    #         if self._if_unit_has_shield(unit) and unit.shield < unit.shield_max - 1e-8:
    #             agent["status"] = "hurt"
    #         elif not self._if_unit_has_shield(unit) and unit.health < unit.health_max - 1e-8:
    #             agent["status"] = "hurt"
    #         else:
    #             agent["status"] = "normal"

    def _lock_hp(self):
        debug_command = []
        for agent in self.agents.values():
            unit = agent["unit"]

            if not self._if_unit_has_shield(unit):
                debug_command.append(
                    d_pb.DebugCommand(
                        unit_value=d_pb.DebugSetUnitValue(
                            unit_tag=unit.tag,
                            unit_value=d_pb.DebugSetUnitValue.Life,
                            value=10000
                        )
                    )
                )
            else:
                debug_command.append(
                    d_pb.DebugCommand(
                        unit_value=d_pb.DebugSetUnitValue(
                            unit_tag=unit.tag,
                            unit_value=d_pb.DebugSetUnitValue.Shields,
                            value=10000
                        )
                    )
                )
        
        self.controller.debug(debug_command)

    # State
    def _get_state(self):
        agent_states = [
            {
                "name": name,
                "pos": [agent["unit"].pos.x, agent["unit"].pos.y],
                "status": agent["status"],
            }
            for name, agent in self.agents.items()
        ]
        return {"done": False,
                "feedback": self.agents[self.player_name]["status"],
                "agents": agent_states}

    def _get_rgb(self):
        render = self.obs.observation.render_data
        h = render.map.size.y
        w = render.map.size.x
        data = render.map.data  # bytes
        img = np.frombuffer(data, dtype=np.uint8)
        img = img.reshape((h, w, 3)).copy()
        img = img[:, :, [2, 1, 0]]
        return img

    # SC2 Commands
    def _debug_create_unit(self, unit_name, owner, x, y):
        return d_pb.DebugCommand(
                    create_unit=d_pb.DebugCreateUnit(
                        unit_type=UNIT_REGISTRY[unit_name],
                        owner=owner,
                        pos=sc_common.Point2D(x=x, y=y),
                        quantity=1,
                    )
                )

    def _action_move(self, agent_name, x, y):
        return sc_pb.Action(
            action_raw=r_pb.ActionRaw(
                unit_command=r_pb.ActionRawUnitCommand(
                        ability_id=SC2_ACTIONS["move"],
                        target_world_space_pos=sc_common.Point2D(x=x, y=y),
                        unit_tags=[self.agents[agent_name]["unit"].tag],
                        queue_command=False,
                )
            )
        )

    def _action_hold(self, agent_name):
        return sc_pb.Action(
            action_raw=r_pb.ActionRaw(
                unit_command=r_pb.ActionRawUnitCommand(
                        ability_id=SC2_ACTIONS["hold"],
                        unit_tags=[self.agents[agent_name]["unit"].tag],
                        queue_command=False,
                )
            )
        )

    def _action_attack_point(self, agent_name, x, y):
        return sc_pb.Action(
            action_raw=r_pb.ActionRaw(
                unit_command=r_pb.ActionRawUnitCommand(
                    ability_id=SC2_ACTIONS["attack"],
                    target_world_space_pos=sc_common.Point2D(x=x, y=y),
                    unit_tags=[self.agents[agent_name]["unit"].tag],
                    queue_command=False,
                )
            )
        )

    def _action_attack_agent(self, agent_name, target_name):
        return sc_pb.Action(
            action_raw=r_pb.ActionRaw(
                unit_command=r_pb.ActionRawUnitCommand(
                        ability_id=SC2_ACTIONS["attack"],
                        target_unit_tag=self.agents[target_name]["unit"].tag,
                        unit_tags=[self.agents[agent_name]["unit"].tag],
                        queue_command=False,
                )
            )
        )        

    def _action_move_camera(self, x, y):
        return sc_pb.Action(
            action_raw=r_pb.ActionRaw(
                camera_move=r_pb.ActionRawCameraMove(
                    center_world_space=sc_common.Point(x=x, y=y)
                )
            )
        )

    def _get_nearest_enemy(self, agent_name):
        agent = self.agents[agent_name]
        unit = agent["unit"]

        ux, uy = unit.pos.x, unit.pos.y
        my_owner = agent["owner"]

        min_dist = float("inf")
        nearest_enemy_name = None

        for name, other in self.agents.items():
            if name == agent_name:
                continue

            # if other["owner"] == my_owner:
            #     continue

            other_unit = other["unit"]

            dx = other_unit.pos.x - ux
            dy = other_unit.pos.y - uy
            dist = dx * dx + dy * dy

            if dist < min_dist:
                min_dist = dist
                nearest_enemy_name = name

        return nearest_enemy_name

    # Strategy
    def _strategy_rand(self):
        return random.choice(self.player_action_space)

    def _strategy_imitate(self):
        return copy.deepcopy(self.action[self.player_name])

    def _step(self, action):
        if self.player_name not in action:
            raise ValueError("Player action not given")
        self.action = action
                
        sc_actions = []

        for name, agent in self.agents.items():
            if name in action:
                act_agent = action[name]
            elif agent["strategy"] is not None:
                act_agent = agent["strategy"]()
            else:
                continue # No action for this agent
            
            if isinstance(act_agent, str):
                if act_agent in ACTION_REGISTRY:
                    act_agent = ACTION_REGISTRY[act_agent]
                else:
                    raise ValueError(f"Unknown action string: {act_agent}")

            if act_agent[0] == "move":
                sc_action = self._action_move(name, 
                            agent["unit"].pos.x + act_agent[1][0] * 10,
                            agent["unit"].pos.y + act_agent[1][1] * 10) # long enough, so that can't actually reach
            
            elif act_agent[0] == "hold":
                sc_action = self._action_hold(name)

            elif act_agent[0] == "attack":
                if len(act_agent) == 1: # attack the nearest
                    target_name = self._get_nearest_enemy(name)
                    if target_name == None:
                        raise ValueError("No target found")
                    sc_action = self._action_attack_agent(name, target_name)
                else:
                    sc_action = self._action_attack_point(name, 
                                agent["unit"].pos.x + act_agent[1][0] * 10,
                                agent["unit"].pos.y + act_agent[1][1] * 10)
            
            else:
                raise ValueError(f"Unknown action type: {act_agent[0]}")
                
            sc_actions.append(sc_action)
        
        if sc_actions:
            req = sc_pb.RequestAction(actions=sc_actions)
            self.controller.actions(req)
        self.controller.step(self.len_step)
        self._update_obs()
        self._update_units()
        # self._update_statuses()
        self._lock_hp()
        return self._get_rgb(), self._get_state()
    
    def close(self):
        self.controller.quit()
        self.sc2_proc.close()
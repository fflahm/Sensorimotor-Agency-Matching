import os
import copy
import random
import numpy as np

# Isaac Sim core API
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.prims import XFormPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.sensors.camera import Camera
import isaacsim.core.utils.numpy.rotations as rot_utils
from pxr import UsdGeom, UsdShade, Sdf, Gf, UsdPhysics, PhysxSchema, UsdLux
import carb

from envs.base_env import BaseEnv

STRATEGY_REGISTRY = {
    "random": "_strategy_random",
    "imitate": "_strategy_imitate",
    "chase": "_strategy_chase",
    "flee": "_strategy_flee",
    "stay": "_strategy_stay"
}

class IsaacEnv(BaseEnv):
    def __init__(self, sim_app, configs, seed):
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        self.sim_app = sim_app
        
        settings = carb.settings.get_settings()

        if "render_mode" in configs:
            settings.set("/rtx/rendermode", configs["render_mode"])
        settings.set("/rtx/pathtracing/spp", 16)
        
        # settings = carb.settings.get_settings()

        # spp = settings.get("/rtx/pathtracing/spp")
        # render_mode = settings.get("/rtx/rendermode")
        # samples = settings.get("/rtx/pathtracing/totalSpp")
        # denoiser = settings.get("/rtx/denoiser/enabled")

        # print(spp, render_mode, samples, denoiser)
        # exit()

        self.world = World(stage_units_in_meters=1.0)
        self.stage = self.world.stage

        self.scene_name = configs["id"]
        self.difficulty = configs["difficulty"]
        
        # Process env params
        self.env_params = configs.get("env_params", {})
        self.step_size = self.env_params.get("speed", 0.1)
        self.n_steps = self.env_params.get("n_steps", 100)
        self.grid_bounds = self.env_params.get("grid_bounds", {"x": [-1.5, 1.5], "y": [-1.5, 1.5], "z": [0.5, 2.5]})
        self.cam_params = self.env_params.get("camera", {})
        self.bg_usd_path = configs.get("background", {}).get("path")


        self.action_map = {
            "stay still": {"type": "stay"},
            "hand move up (towards ceiling)": {"type": "move", "basis": "up", "mult": self.step_size},
            "hand move down (towards floor)": {"type": "move", "basis": "up", "mult": -self.step_size},
            "hand move left (to your left-hand side, perpendicular to facing direction)": {"type": "move", "basis": "left", "mult": self.step_size},
            "hand move right (to your right-hand side, perpendicular to facing direction)": {"type": "move", "basis": "left", "mult": -self.step_size},
            "hand move forward (along your facing direction)": {"type": "move", "basis": "forward", "mult": self.step_size},
            "hand move backward (opposite to your facing direction)": {"type": "move", "basis": "forward", "mult": -self.step_size},
        }

        if self.difficulty == "easy":
            self.action_space_text = list(self.action_map.keys())[:5]
            self.strategy_space = ["random", "stay"]
            
        elif self.difficulty == "hard":
            self.action_space_text = list(self.action_map.keys())
            self.strategy_space = ["random", "imitate", "chase", "flee", "stay"]
            
        else:
            raise ValueError(f"Unknown difficulty level: {self.difficulty}. Choose 'easy' or 'hard'.")

        self.agent_configs = configs["agents"]

        self._init_agents()
        self._create_scene()
        self._create_camera()

    def _init_agents(self):
        self.player_name = random.choice([cfg["id"] for cfg in self.agent_configs])
        self.agents = {}

        for cfg in self.agent_configs:
            name = cfg["id"]
            agent = {
                "desc": cfg.get("description", f"Agent {name}"),
                
                "body_usd": cfg.get("body", {}).get("path"),
                "body_pos": np.array(cfg.get("body", {}).get("init_pos", [0,0,0])),
                "body_ori": cfg.get("body", {}).get("init_ori", [0,0,0]),
                "body_scale": cfg.get("body", {}).get("scale", 1.0),
                
                "hand_usd": cfg.get("hand", {}).get("path"),
                "hand_pos": np.array(cfg.get("hand", {}).get("init_pos", [0,0,1])),
                "hand_ori": np.array(cfg.get("hand", {}).get("init_ori", [0,0,0])),
                "hand_scale": cfg.get("hand", {}).get("scale", 1.0),
                "hand_color": cfg.get("hand", {}).get("color", None),
                "collision_radius": cfg.get("hand", {}).get("collision_radius", 0.15),
                "basis": cfg["basis"],
                "status": "normal"
            }

            if name != self.player_name:
                strategy = random.choice(self.strategy_space)
                agent["strategy_type"] = strategy
                agent["strategy"] = getattr(self, STRATEGY_REGISTRY[strategy])
            else:
                agent["strategy_type"] = None
                agent["strategy"] = None

            self.agents[name] = agent

    def _create_scene(self):
        self._create_background()

        self.hand_prims = {}
        for name, agent in self.agents.items():
            if os.path.exists(agent["body_usd"]):
                body_path = f"/World/{name}_Body"
                add_reference_to_stage(usd_path=agent["body_usd"], prim_path=body_path)
                self._disable_physics(body_path)
                body_prim = XFormPrim(prim_paths_expr=body_path)
                
                body_prim.set_world_poses(
                    positions=np.array([agent["body_pos"]]), 
                    orientations=rot_utils.euler_angles_to_quats(np.array([agent["body_ori"]]), degrees=True, extrinsic=False)
                )
                body_prim.set_local_scales(scales=np.array([[agent["body_scale"]]*3]))
            else:
                raise ValueError("Invalid body usd: {}".format(agent["body_usd"]))

            hand_path = f"/World/{name}_Hand"
            if os.path.exists(agent["hand_usd"]):
                add_reference_to_stage(usd_path=agent["hand_usd"], prim_path=hand_path)
                self._disable_physics(hand_path)
            else:
                raise ValueError("Invalid hand usd: {}".format(agent["hand_usd"]))

            hand_prim = XFormPrim(prim_paths_expr=hand_path)
            hand_prim.set_world_poses(
                positions=np.array([agent["hand_pos"]]),
                orientations=rot_utils.euler_angles_to_quats(np.array([agent["hand_ori"]]), degrees=True, extrinsic=False)
            )
            hand_prim.set_local_scales(scales=np.array([[agent["hand_scale"]]*3]))
            
            if agent["hand_color"] is not None and agent["hand_usd"] and os.path.exists(agent["hand_usd"]):
                mat_path = f"/World/Looks/{name}_HandMaterial"
                self._create_and_bind_material(hand_path, mat_path, [c / 255.0 for c in agent["hand_color"]])
            
            self.hand_prims[name] = hand_prim

    def _create_camera(self):
        self.camera = Camera(
            prim_path="/World/Camera",
            frequency=20,
            resolution=(1024, 1024)
        )
        target = np.array(self.cam_params.get("target_pos", [0.75, 0.0, 1.2]))
        azimuth = random.uniform(*self.cam_params.get("azimuth_range", [-45, 45]))
        elevation = random.uniform(*self.cam_params.get("elevation_range", [10, 40]))
        radius = random.uniform(*self.cam_params.get("radius_range", [2.0, 3.5]))
        
        az_rad = np.radians(azimuth)
        el_rad = np.radians(elevation)
        
        x = radius * np.cos(el_rad) * np.sin(az_rad)
        y = -radius * np.cos(el_rad) * np.cos(az_rad)
        z = radius * np.sin(el_rad)
        
        cam_pos = target + np.array([x, y, z])
        set_camera_view(eye=cam_pos.tolist(), target=target.tolist(), camera_prim_path="/World/Camera")
        self.camera.set_focal_length(self.cam_params.get("focal_length", 3.0))

    def _create_background(self):
        if self.bg_usd_path and os.path.exists(self.bg_usd_path):
            add_reference_to_stage(usd_path=self.bg_usd_path, prim_path="/World/SimpleRoom")

    def _create_and_bind_material(self, prim_path, mat_path, color, metallic=0.0, roughness=0.5):     
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid(): return
        mat_path_sdf = Sdf.Path(mat_path)
        mat = UsdShade.Material.Define(self.stage, mat_path_sdf)
        shader = UsdShade.Shader.Define(self.stage, mat_path_sdf.AppendChild("PreviewSurface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(prim).Bind(mat)

    def _disable_physics(self, prim_path):
        from pxr import UsdPhysics, PhysxSchema
        for sub_prim in self.stage.Traverse():
            if str(sub_prim.GetPath()).startswith(prim_path):
                if sub_prim.HasAPI(UsdPhysics.RigidBodyAPI): sub_prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
                if sub_prim.HasAPI(UsdPhysics.CollisionAPI): sub_prim.RemoveAPI(UsdPhysics.CollisionAPI)
                if sub_prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI): sub_prim.RemoveAPI(PhysxSchema.PhysxRigidBodyAPI)
                if sub_prim.HasAPI(PhysxSchema.PhysxCollisionAPI): sub_prim.RemoveAPI(PhysxSchema.PhysxCollisionAPI)
                if sub_prim.HasAPI(UsdPhysics.ArticulationRootAPI): sub_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if sub_prim.HasAPI(PhysxSchema.PhysxArticulationAPI): sub_prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
                if sub_prim.IsA(UsdPhysics.Joint):
                    sub_prim.SetActive(False)

    def _get_parameters(self):
        return {
            "env_name": "isaac",
            "scene_name": self.scene_name,
            "player_name": self.player_name,
            "agents": {name: {"desc": a["desc"], "strategy": a["strategy_type"]} for name, a in self.agents.items()},
            "player_action_space_text": self.action_space_text,
            "full_action_space_text": list(self.action_map.keys()),
        }

    def _reset(self):
        self.world.reset()
        self.camera.initialize()
        for _ in range(self.n_steps):
            self.world.step(render=True)
        for name in self.agents:
            self.agents[name]["status"] = "normal"
        return self._get_image(), self._get_state()

    def _step(self, action_dict):
        if self.player_name not in action_dict: 
            raise ValueError("Missing player action")
        self.current_action = action_dict

        proposed_positions = {}
        
        for name, agent in self.agents.items():
            if name in action_dict:
                act_name = action_dict[name]
            else:
                act_name = agent["strategy"](name)
                
            act_def = self.action_map[act_name]
            
            if act_def["type"] == "move":
                new_pos = agent["hand_pos"] + agent["basis"][act_def["basis"]] * act_def["mult"]
                clipped_pos = np.clip(
                    new_pos, 
                    [self.grid_bounds["x"][0], self.grid_bounds["y"][0], self.grid_bounds["z"][0]], 
                    [self.grid_bounds["x"][1], self.grid_bounds["y"][1], self.grid_bounds["z"][1]]
                )
                agent["status"] = "wall_isaac" if not np.allclose(new_pos, clipped_pos) else "normal"
                proposed_positions[name] = clipped_pos
            else:
                proposed_positions[name] = agent["hand_pos"]

        names = list(proposed_positions.keys())
        
        if len(names) >= 2:
            dist = np.linalg.norm(proposed_positions[names[0]] - proposed_positions[names[1]])
            rad_sum = self.agents[names[0]]["collision_radius"] + self.agents[names[1]]["collision_radius"]
            if dist < rad_sum:
                self.agents[names[0]]["status"] = "collide_isaac" 
                self.agents[names[1]]["status"] = "collide_isaac"
                for name in names:
                    proposed_positions[name] = self.agents[name]["hand_pos"] 

        for name in names:
            self.agents[name]["hand_pos"] = proposed_positions[name]
            if name in self.hand_prims:
                self.hand_prims[name].set_world_poses(
                    positions=np.array([self.agents[name]["hand_pos"]]),
                    orientations=rot_utils.euler_angles_to_quats(np.array([self.agents[name]["hand_ori"]]), degrees=True, extrinsic=False)
                )

        for _ in range(self.n_steps):
            self.world.step(render=True)

        return self._get_image(), self._get_state()

  
    # NPC Strategies
    def _strategy_random(self, name=None): 
        return random.choice(self.action_space_text)
        
    def _strategy_imitate(self, name=None): 
        return copy.deepcopy(self.current_action.get(self.player_name, "stay still"))
        
    def _strategy_stay(self, name=None): 
        return "stay still"

    def _strategy_chase(self, name):
        if not name or self.player_name not in self.agents: 
            return "stay still"
            
        my_pos = self.agents[name]["hand_pos"]
        player_pos = self.agents[self.player_name]["hand_pos"]
        diff_vec = player_pos - my_pos 
        
        best_action = "stay still"
        max_dot = 0.0
        
        for act_name in self.action_space_text:
            act_def = self.action_map[act_name]
            if act_def["type"] == "stay": 
                continue
                
            dot_product = np.dot(self.agents[name]["basis"][act_def["basis"]] * act_def["mult"], diff_vec)
            if dot_product > max_dot:
                max_dot = dot_product
                best_action = act_name
                
        return best_action

    def _strategy_flee(self, name):
        if not name or self.player_name not in self.agents: 
            return "stay still"
            
        my_pos = self.agents[name]["hand_pos"]
        player_pos = self.agents[self.player_name]["hand_pos"]
        diff_vec = my_pos - player_pos 
        
        best_action = "stay still"
        max_dot = 0.0
        
        for act_name in self.action_space_text:
            act_def = self.action_map[act_name]
            if act_def["type"] == "stay": 
                continue
                
            dot_product = np.dot(self.agents[name]["basis"][act_def["basis"]] * act_def["mult"], diff_vec)
            if dot_product > max_dot:
                max_dot = dot_product
                best_action = act_name
                
        return best_action

    def _get_state(self):
        return {
            "feedback": self.agents[self.player_name]["status"],
            "done": False,
            "agents": [
                {
                    "name": n, 
                    "pos": a["hand_pos"].tolist(), 
                    "ori": a["hand_ori"].tolist(),
                    "status": a["status"]
                } for n, a in self.agents.items()
            ]
        }

    def _get_image(self, max_retry=10):
        for i in range(max_retry):
            rgb = self.camera.get_rgb()
            if rgb is None:
                self.step_wait(self.n_steps)
                continue

            mean_val = np.mean(rgb)
            std_val = np.std(rgb)
            non_bg_ratio = np.mean(
                np.logical_and(rgb > 10, rgb < 245)
            )

            if mean_val < 2 or mean_val > 253 or std_val < 1 or non_bg_ratio < 0.5:
                self.step_wait(self.n_steps)
                continue            
            return rgb

        print("[ERROR] Failed to get valid frame after retries")
        return rgb

    def step_wait(self, n_steps=10000):
        for _ in range(n_steps):
            self.world.step(render=True)

    def close(self):
        if self.sim_app: self.sim_app.close()
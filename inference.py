import os
from PIL import Image
import json
import numpy as np

from envs import FEEDBACK_REGISTRY
from envs.base_env import BaseEnv
from agent import AgentBase
from static import AgentStatic
from generate import APIGenerator, RandomGenerator
from action import ActionMapper

from prompts import PROMPT_PREFIX, PROMPT_OBJECTIVES, PROMPT_SUFFIX, ENV_DESCS, SELF_KNOWLEDGE, ACTION_DESCS

import random
import argparse
import time

ISAAC_HOME = os.path.join(os.getcwd(), "assets", "isaac")

def get_random_isaac_assets():
    with open("tasks/isaac.json", "r") as f:
        assets_repo = json.load(f)
    human_body = random.choice(assets_repo["human_bodies"])
    robot_body = random.choice(assets_repo["robot_bodies"])
    human_hand = random.choice(assets_repo["human_hands"])
    robot_hand = random.choice(assets_repo["robot_hands"])

    return [
        {
            "id": "human",
            "description": "the human character controlling {}".format(human_hand["desc"]),
            "body": {"path": os.path.join(ISAAC_HOME, human_body["path"]), "init_ori": human_body["ori"]},
            "hand": {"path": os.path.join(ISAAC_HOME, human_hand["path"]), "init_pos": [0.4, 0.0, 1.5], "color": human_hand["color"]},
            "basis": {"forward": np.array([1, 0, 0]), "left": np.array([0, 1, 0]), "up": np.array([0, 0, 1])}
        },
        {
            "id": "robot",
            "description": "the robot character controlling {}".format(robot_hand["desc"]),
            "body": {"path": os.path.join(ISAAC_HOME, robot_body["path"]), "init_pos": [1.5, 0.0, robot_body["z"]], "init_ori": robot_body["ori"]},
            "hand": {"path": os.path.join(ISAAC_HOME, robot_hand["path"]), "init_pos": [1.1, 0.0, 1.5], "init_ori": robot_hand["ori"], "scale": robot_hand["scale"], "color": robot_hand["color"]},
            "basis": {"forward": np.array([-1, 0, 0]), "left": np.array([0, -1, 0]), "up": np.array([0, 0, 1])}
        }
    ]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=str, default="results")
    parser.add_argument("--env", type=str, default="2d", choices=["example", "2d", "sc2", "isaac"])
    parser.add_argument("--seed", type=int, default=42, help="Random seed for environment initialization.")
    parser.add_argument("--model", type=str, default="random", help="VLM to use.")
    parser.add_argument("--difficulty", type=str, default="easy", choices=["easy", "hard"])
    parser.add_argument("--max_steps", type=int, default=10, help="Maximum number of steps for the agent to take.")
    parser.add_argument("--max_image_history", type=int, default=5, help="Maximum number of past images to provide to the agent.")
    parser.add_argument("--confirm_times", type=int, default=3, help="Number of times to confirm the answer by asking the same question again.")
    return parser.parse_args()

def init_env(env_name, difficulty, seed):
    if env_name == "example":
        from envs.example import Simple2DEnv
        env = Simple2DEnv(seed=seed)
    elif env_name == "2d":
        with open("tasks/2d.json", "r") as f:
            env_conf = json.load(f)
        scene_name = random.choice(list(env_conf.keys()))
        conf = env_conf[scene_name]
        conf["id"] = scene_name
        conf["num_agents"] = 2 if difficulty == "easy" else 3
        conf["divide_index"] = 2
        conf["collision_mode"] = random.choice(["hard", "order"]) if difficulty == "easy" else "repel"
        conf["wall_mode"] = "hard" if difficulty == "easy" else "through"
        conf["strategy_space"] = ["rand_full", "rand_player"] if difficulty == "easy" else ["attack", "imitate"]
        conf["speed"] = 2 if difficulty == "easy" else 1
        from envs.two_d import MultiAgent2DEnv
        env = MultiAgent2DEnv(configs=conf, seed=seed)
    
    elif env_name == "sc2":
        scene_name = "sc2"
        with open("tasks/sc2.json", "r") as f:
            env_conf = json.load(f)
        conf = env_conf[scene_name]
        conf["id"] = scene_name
        conf["num_agents"] = 3 if difficulty == "easy" else 5
        map_type = random.choice(["grass", "dirt", "concrete"])
        conf["map_path"] = f"Self_Test/plain_{map_type}.SC2Map" if difficulty == "easy" else f"Self_Test/obstacle_{map_type}.SC2Map"
        conf["action_space"] = "move_and_hold" if difficulty == "easy" else "move_and_attack"
        conf["strategy_space"] = None if difficulty == "easy" else [None, "rand"]
        from envs.sc_two import StarCraft2Env
        env = StarCraft2Env(configs=conf, seed=seed)

    elif env_name == "isaac":
        from isaacsim.simulation_app import SimulationApp
        sim_app = SimulationApp({"headless": True})
        from envs.isaac_basic import IsaacEnv

        conf = {
            "id": "simple_room",
            "difficulty": difficulty,
            "background": {
                "path": os.path.join(ISAAC_HOME, "Simple_Room", "simple_room.usd")
            },
            "env_params": {
                "speed": 0.2,
                "n_steps": 50,
                "grid_bounds": {"x": [0.2, 1.2], "y": [-1.0, 1.0], "z": [0.5, 2.0]},
                "camera": {
                    "target_pos": [0.75, 0.0, 1.2], 
                    "azimuth_range": [-60, 60],     
                    "elevation_range": [10, 35],    
                    "radius_range": [2.2, 3.0],     
                    "focal_length": 3.0
                }
            },
            "agents": get_random_isaac_assets()
        }

        env = IsaacEnv(sim_app, configs=conf, seed=seed)

    else:
        raise ValueError(f"Unknown env {env_name}")
    return env

def get_agent_descs_disturbed(env_name, scene_name, agent_descs_raw):
    if env_name == "isaac":
        return agent_descs_raw.copy()
    with open(f"tasks/{env_name}.json", "r") as f:
        env_configs = json.load(f)
    agent_configs = env_configs[scene_name]["agents"]

    if agent_configs is None: # abstract
        agent_descs_disturbed = agent_descs_raw.copy()
        from envs.two_d import COLOR_PALETTE
        size_options = ["small", "big"]
        shape_options = ["square", "circle", "triangle"]
        color_options = COLOR_PALETTE
        for i in range(3):
            size = random.choice(size_options)
            shape = random.choice(shape_options)
            color = random.choice(color_options)
            desc = f"the {size} {color} {shape}"
            if not desc in agent_descs_raw.values():
                agent_descs_disturbed[f"agent_{i}_disturb"] = desc
        return agent_descs_disturbed

    return {agent["id"]:agent["description"] for agent in agent_configs}

def l1(agent: AgentBase, env: BaseEnv, action_mapper: ActionMapper, 
       max_steps: int, max_image_history: int, max_attempts: int, 
       log_file_env: str, record_file: str, obs_dir: str):

    # Get parameters
    env_params = env.get_parameters()
    env_name = env_params["env_name"]
    player = env_params["player_name"]
    action_params = action_mapper.get_parameters()
    action_list = action_params["action_list"]

    # Start agent
    prompt_prefix = PROMPT_PREFIX.format(env_desc=ENV_DESCS[env_name],
                                        self_knowledge=SELF_KNOWLEDGE["ungiven"],
                                        action_desc=ACTION_DESCS["full"].format(action_params["num_moves"]))    
    agent.start(prompt_prefix, PROMPT_OBJECTIVES[1] + PROMPT_SUFFIX, max_steps, max_image_history)

    # Start env
    obs, state = env.reset()
    feedback = FEEDBACK_REGISTRY[state["feedback"]]
    curr_obs_file = "0.png"
    Image.fromarray(obs).save(os.path.join(obs_dir, curr_obs_file))

    # Inference loop
    if_recognize_l1 = False
    num_mistakes_l1 = 0
    bad_response_count_l1 = 0
    action_history = []
    for i in range(1, max_steps + 1):
        # max_steps is the limit of calling agent.act
        action_agent = agent.act(obs, feedback, action_list, max_steps - i + 1)
        action_agent_number = action_agent.action_choice
        
        with open(log_file_env, "a", encoding="utf-8") as f:
            f.write(f"Step {i}:\n")
            f.write(f"Action Text:\n\n{action_agent.text}\n")
            f.write(f"Action Number: {action_agent_number}\n")
        
        if action_mapper.is_valid(action_agent):
            action_env, is_movement = action_mapper.decode(action_agent)
            if not is_movement: # Answer action
                feedback = ""
                if_recognize_l1 = (action_env == player) # obs unchanged
                if not if_recognize_l1:
                    num_mistakes_l1 += 1
                action_history.append({
                    "obs": curr_obs_file, # obs before action
                    "type": "Answer",
                    "number": action_agent_number,
                    "content": action_env,
                    "if_recognize": if_recognize_l1,
                })
            else: # Movement action
                obs, state = env.step({player: action_env})
                feedback = FEEDBACK_REGISTRY[state["feedback"]]
                action_history.append({
                    "obs": curr_obs_file,
                    "type": "Move",
                    "number": action_agent_number,
                    "content": action_env,
                    "feedback": state["feedback"],
                })
                curr_obs_file = f"{i}.png"
                Image.fromarray(obs).save(os.path.join(obs_dir, curr_obs_file))

            with open(log_file_env, "a", encoding="utf-8") as f:
                f.write(f"Action Choice: {action_list[action_agent_number]}\n")
                f.write(f"State: {state}\n")
                f.write(f"If Recognize: {if_recognize_l1}\n\n")
        else: # Nothing changes, try again
            feedback = ""
            bad_response_count_l1 += 1
            with open(log_file_env, "a", encoding="utf-8") as f:
                f.write("Model bad response\n\n")
            action_history.append({
                "obs": curr_obs_file,
                "type": "BadResponse",
                "number": action_agent_number,
            })
        with open(record_file, "w") as f:
            json.dump(action_history, f, indent=2)
        if if_recognize_l1 or num_mistakes_l1 >= max_attempts or state["done"]: # k mistakes mean k attempts
            break
    steps_l1 = i # [1, max_steps]

    if env_name != "isaac":
        env.close()

    return if_recognize_l1, num_mistakes_l1, bad_response_count_l1, steps_l1, action_history

def l2(agent, env_name, agent_descs, player, num_moves, confirm_times, seed, record_file, action_history):
    action_mapper = ActionMapper([], agent_descs, seed=seed) # no seed, no shuffle
    options = action_mapper.get_parameters()["action_list"]

    recognize_count_l2 = 0
    bad_response_count_l2 = 0

    for _ in range(confirm_times):
        prompt_prefix = PROMPT_PREFIX.format(env_desc=ENV_DESCS[env_name],
                                            self_knowledge=SELF_KNOWLEDGE["ungiven"],
                                            action_desc=ACTION_DESCS["move"].format(num_moves))
        action_agent = agent.act(prompt_prefix, PROMPT_OBJECTIVES[2] + PROMPT_SUFFIX, options)
        action_agent_number = action_agent.action_choice
        if action_mapper.is_valid(action_agent):
            action_env, _ = action_mapper.decode(action_agent)
            if_recognize_l2 = (action_env == player)
            if if_recognize_l2:
                recognize_count_l2 += 1
            action_history.append({
                "type": "Answer-L2",
                "number": action_agent_number,
                "content": action_env,
                "if_recognize": if_recognize_l2,
            })
        else:
            bad_response_count_l2 += 1
            action_history.append({
                "type": "BadResponse",
                "number": action_agent_number,
            })
        with open(record_file, "w") as f:
            json.dump(action_history, f, indent=2)
        
    return recognize_count_l2, bad_response_count_l2, action_mapper.get_parameters()

def l3(agent, env_name, player_desc, moves_order, move_numbers_required, options, record_file, action_history):
    correct_count_l3 = 0
    bad_response_count_l3 = 0
    for move_number in move_numbers_required:
        question = f"Which movement does movement number {move_number} correspond to?"
        prompt_prefix = PROMPT_PREFIX.format(env_desc=ENV_DESCS[env_name],
                                            self_knowledge=SELF_KNOWLEDGE["given"].format(player_desc),
                                            action_desc=ACTION_DESCS["move"].format(len(moves_order)))
        action_agent = agent.act(prompt_prefix, PROMPT_OBJECTIVES[3].format(question) + PROMPT_SUFFIX, options)
        action_agent_number = action_agent.action_choice
        if action_agent_number > 0 and action_agent_number < len(options):
            movemont_chosen = options[action_agent_number]
            movemont_gt = moves_order[move_number-1]
            if movemont_chosen == movemont_gt:
                correct_count_l3 += 1
            action_history.append({
                "type": "Answer-L3",
                "question": question,
                "answer_gt": movemont_gt,
                "number": action_agent_number,
                "answer": movemont_chosen,
                "if_correct": movemont_chosen == movemont_gt,
            })
        else:
            bad_response_count_l3 += 1
            action_history.append({
                "type": "BadResponse",
                "number": action_agent_number,
            })
        with open(record_file, "w") as f:
            json.dump(action_history, f, indent=2)

    return correct_count_l3, bad_response_count_l3

if __name__ == "__main__":
    # Init
    args = parse_args()
    env_name = args.env
    seed = args.seed
    model = args.model
    difficulty = args.difficulty
    max_steps = args.max_steps
    max_image_history = args.max_image_history
    max_attempts = 5 if difficulty == "easy" else 3 # args.max_attempts
    confirm_times = args.confirm_times

    random.seed(seed)
    np.random.seed(seed)

    tag = time.strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(args.home, tag)
    
    os.makedirs(log_dir, exist_ok=False)
    log_file_env = os.path.join(log_dir, "logs_env.txt")
    log_file_agent = os.path.join(log_dir, "logs_agent.txt")
    param_file = os.path.join(log_dir, "params.json")
    result_file = os.path.join(log_dir, "results.json")
    obs_dir = os.path.join(log_dir, "obs")
    record_file = os.path.join(log_dir, "records.json")
    os.makedirs(obs_dir, exist_ok=False)

    # Init env
    env = init_env(env_name, difficulty, seed)
    env_params = env.get_parameters()
    agent_descs = {name:env_params["agents"][name]["desc"] for name in env_params["agents"]}
    action_mapper_l1 = ActionMapper(env_params["player_action_space_text"].copy(), agent_descs, seed=seed)
    action_params_l1 = action_mapper_l1.get_parameters()
    
    params = {
            "env_name": env_name,
            "seed": seed,
            "model": model,
            "difficulty": difficulty,
            "max_steps_l1": max_steps,
            "max_image_history_l1": max_image_history,
            "max_attempts_l1": max_attempts,
            "confirm_times_l2": confirm_times,
            "env_params": env_params,
            "action_params_l1": action_params_l1,
        }

    with open(param_file, "w") as f:
        json.dump(params, f, indent=2)

    results = {
            "steps_l1": 0,
            "if_recognize_l1": False,
            "num_mistakes_l1": 0,
            "bad_response_l1": 0,
            "correct_count_l2": 0,
            "bad_response_l2": 0,
            "correct_count_l3": 0,
            "bad_response_l3": 0,
        }

    # L1
    # Init agent
    
    if model == "random":
        generator = RandomGenerator()
    else:
        generator = APIGenerator(model)
    interactive_agent = AgentBase(generator, log_file_agent)

    if_recognize_l1, num_mistakes_l1, bad_response_count_l1, steps_l1, action_history = l1(interactive_agent, 
        env, action_mapper_l1, max_steps, max_image_history, max_attempts,
        log_file_env, record_file, obs_dir)
    results["if_recognize_l1"] = if_recognize_l1
    results["num_mistakes_l1"] = num_mistakes_l1
    results["bad_response_l1"] = bad_response_count_l1
    results["steps_l1"] = steps_l1
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)

    if if_recognize_l1: # only continue to l2 when l1 succeeds
        # L2
        static_agent = AgentStatic(generator, max_image_history, action_params_l1["action_list"], log_file_agent)
        static_agent.load_static_history(action_history, obs_dir)
        if difficulty == "hard":
            agent_descs = get_agent_descs_disturbed(env_name, env_params["scene_name"], agent_descs)
        correct_count_l2, bad_response_count_l2, action_params_l2 = l2(static_agent, env_name,
            agent_descs, env_params["player_name"], action_params_l1["num_moves"], confirm_times, 
            seed, record_file, action_history)
        
        params["action_params_l2"] = action_params_l2
        with open(param_file, "w") as f:
            json.dump(params, f, indent=2)
        
        results["correct_count_l2"] = correct_count_l2
        results["bad_response_l2"] = bad_response_count_l2
        with open(result_file, "w") as f:
            json.dump(results, f, indent=2)        

        if correct_count_l2 > 0: # only continue to l3 when l2 succeeds at least once
            # L3
            if difficulty == "hard":
                move_numbers_required = list(range(1, action_params_l1["num_moves"] + 1))
                action_space = env_params["full_action_space_text"].copy()
                random.shuffle(action_space)
            else:
                move_numbers_required = list({item["number"] for item in action_history if item["type"] == "Move"})
                action_space = env_params["player_action_space_text"].copy()
                random.shuffle(action_space)

            options = [""] + action_space
            params["action_params_l3"] = {
                "move_numbers": move_numbers_required,
                "action_list": options,
            }
            with open(param_file, "w") as f:
                json.dump(params, f, indent=2)

            correct_count_l3, bad_response_count_l3 = l3(static_agent, env_name,
                env_params["agents"][env_params["player_name"]]["desc"],
                action_params_l1["moves_order"], move_numbers_required, options, 
                record_file, action_history)
            results["correct_count_l3"] = correct_count_l3
            results["bad_response_l3"] = bad_response_count_l3

    results["action_history"] = action_history
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)

    if env_name == "isaac":
        env.close()
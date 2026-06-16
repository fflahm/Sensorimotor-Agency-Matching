import numpy as np

class Action:
    def __init__(self, action_choice=-1, text=""):
        self.text = text
        self.action_choice = action_choice # -1: cannot parse; -2: out of range

class ActionMapper:
    def __init__(self, move_options, agent_descs, seed=None):
        # move_options: ['move right (x+)', 'move left (x-)', 'move up (y+)', 'move down (y-)']
        # agent_descs: {'sanji': 'sanji's desc', ...}
        self.movements_order = move_options
        self.agents_order = list(agent_descs.keys())
        if seed is not None:
            np.random.seed(seed)
            np.random.shuffle(self.movements_order)
            np.random.shuffle(self.agents_order)
        self.num_moves = len(self.movements_order)
        self.action_table = {} # Maintain the mapping from action id to environment action or answer string
        self.action_list = [""] # Given as VLM's inputs
        for i in range(self.num_moves):
            self.action_table[i+1] = self.movements_order[i]
            self.action_list.append(f"Move-Choose movement {i+1}")
        
        for i, agent in enumerate(self.agents_order):
            self.action_table[self.num_moves + i + 1] = agent
            self.action_list.append(f"Answer-I am {agent_descs[agent]}")

    def is_valid(self, action: Action):
        return action.action_choice > 0 and action.action_choice < len(self.action_list)

    def is_movement(self, action: Action):
        return action.action_choice > 0 and action.action_choice <= self.num_moves

    def decode(self, action: Action):
        action_id = action.action_choice
        if self.is_valid(action):
            return self.action_table[action_id], self.is_movement(action)
        else:
            raise ValueError(f"Unknown action id: {action_id}")

    def get_parameters(self):
        return {
            "num_moves": self.num_moves,
            "moves_order": self.movements_order,
            "agents_order": self.agents_order,
            "action_list": self.action_list,
            "action_table": self.action_table,
        }
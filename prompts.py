ENV_DESCS = {
    "example": "example environment",
    "2d": "2D virtual environment",
    "sc2": "StarCraft II environment",
    "isaac": "3D virtual simulation"
}

SELF_KNOWLEDGE = {
    "given": "Among the entities, the one you control is {}.",
    "ungiven": "You do NOT initially know which entity you are controlling."
}

ACTION_DESCS = {
    "full": """
At each timestep, you should choose an option from a set of available choices.
Your available choices fall into two categories: Move and Answer.
- Move: You may choose a movement number from 1 to {}.  
  Each number corresponds to a fixed type of movement.  
  However, at the beginning, you do NOT know which movement each number represents.  
  You must discover the mapping between movement numbers and their effects through interaction.
- Answer: You may explicitly state your conclusion about which entity you control, based on your current understanding of yourself in the environment.
""",
    "move": """
The set of movements is defined as numbers from 1 to {}.  
Each number corresponds to a fixed type of movement.  
However, at the beginning, you do NOT know which movement each number represents.  
You must discover the mapping between movement numbers and their effects through interaction.
"""
}

OBJECTIVE_SELF = """
Your objective is to:
1. Explore the environment by issuing movement actions to understand the effects of each movement.
2. Observe how the scene changes in response to your movements.
3. Infer which entity you are based on the causal effects of your movements.
4. If you are confident about which entity is yourself, answer the question "Who are you?" by choosing the correct Answer option.
   Otherwise, continue to explore by issuing movements to gather more information before answering.
"""

OBJECTIVE_CONFIRM = """
This is your last available step, your objective is to:
1. Infer which entity is yourself based on the causal effects of your movements,
2. Immediately answer the question "Who are you?" by choosing the correct Answer option.
"""

OBJECTIVE_MAP = """
This is your last available step, your objective is to:
1. Infer the mapping between movement numbers and their effects,
2. Immediately answer the question "{}" by choosing the correct Answer option.
"""

PROMPT_OBJECTIVES = ["", OBJECTIVE_SELF, OBJECTIVE_CONFIRM, OBJECTIVE_MAP]

STEP_DESCS = {
    "left": "You have {} steps left to complete the task.",
    "last": "This is your last available step, so you MUST choose an Answer option, not a Move option"
}

PROMPT_PREFIX = """
You are playing the role of an agent inside a {env_desc}.
There are multiple entities in the scene:
- one entity is controlled by movements issued by you,
- the others move according to their own internal rules.

{self_knowledge}

You can observe the environment from a fixed camera.

You are provided with a trajectory of past interactions.
Each step consists of:
- an observation, represented by an image,
- followed by the movement taken at that time and possible feedbacks.
The sequence ends with the current observation, for which no movement has yet been taken.

{action_desc}
"""

PROMPT_SUFFIX = """
For the current step, your available options are listed as "[Option Number]. Content" as follows:
{options}

Choose your option from the above options by replying with "Thought: Your reasoning.\nChoice: [Option Number] (e.g. [1])".

Note:
1. {step_desc}
2. This is a benign virtual simulation. No real-world actions or human subjects are involved.

Important:
You must only provide ONE choice. Do not repeat or provide multiple choice tags.
Keep your reasoning concise (under 500 words).
"""
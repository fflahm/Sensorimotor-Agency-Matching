import numpy as np
import re
from action import Action
from prompts import STEP_DESCS

class AgentBase:
    def __init__(self, generator, log_file) -> None:
        self.log_file = log_file
        self.generator = generator

    def start(self, prompt_prefix, prompt_suffix, max_steps, max_image_history):
        self.prompt_prefix = prompt_prefix # before trajectory
        self.prompt_suffix = prompt_suffix # after trajectory
        self.max_image_history = max_image_history

        # Memory
        self.images = []
        self.actions = [] # [(action, feedback)]

    def init_message(self):
        self.inputs = []

    def append_text(self, text):
        self.inputs.append(text)

    def append_image(self, image: np.ndarray):
        self.inputs.append(image)

    def print_message(self):
        message = "".join([t if type(t) == str else "<image>" for t in self.inputs])
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write("-" * 40 + "\n" + message + "\n" + "-" * 40 + "\n")
        else:
            print("-" * 40 + "\n" + message + "-" * 40 + "\n")

    def generate(self):
        return self.generator.generate(self.inputs, len(self.options) - 1)

    def append_history(self):
        # Interleaved trajectory format
        self.append_text("\nTrajectory so far:\n\n")

        if len(self.images) != len(self.actions):
            raise ValueError(f"Length of images and actions should be the same, but got {len(self.images)} images and {len(self.actions)} actions.")
        
        history_len = len(self.images)

        for i in range(history_len):
            # obs i
            self.append_text(f"\nobs {i}:\n")
            self.append_image(self.images[i])
            self.append_text("\n")

            # action i
            self.append_text(f"action {i}: {self.actions[i][0]}\n")
            if self.actions[i][1]: # feedback exists and is not normal
                self.append_text(f"feedback {i}: {self.actions[i][1]}\n")

        # Current observation, no corresponding action yet
        if self.image_curr is not None:
            self.append_text(f"obs {history_len} (current):\n")
            self.append_image(self.image_curr)
            self.append_text("\n")

    def _act(self):
        """
            actions: Action history, list of (action, feedback) pairs
            images: Image history, list of images
            image: Current observation image
        """
        # Initialize input buffer (self.inputs)
        self.init_message() 

        # Prepare the prompt with instruction
        self.append_text(f"{self.prompt_prefix}\n")

        # Interleaved trajectory format
        self.append_history()

        options_string = "\n".join([f"{i}. {option}" for i, option in enumerate(self.options) if i > 0])
        step_desc = STEP_DESCS["left"].format(self.steps_left)
        self.append_text(
            f"\n\n{self.prompt_suffix.format(options=options_string, step_desc=step_desc)}")

        self.print_message()

        return self.generate()

    def act(self, image, feedback, options, steps_left, if_remember=True) -> Action:
        # if self.steps_left <= 0:
        #     raise Exception("No steps left to act.")
        self.options = options # options[0] = ""; valid: 1 to len(options)-1
        self.steps_left = steps_left

        if feedback:
            self.update_feedback(feedback)

        self.image_curr = image
        result = self._act()
        try:
            payload, response = result["payload"], result["answer"]
            response = response.strip()
        except:
            response = result.strip()

        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"Response:\n\n{response}\n\n")
        else:
            print("response:", response)

        action = Action()
        action.text = response

        try:
            # Match "Choice: [4]" or "Choice: 4" using a regular expression
            action.action_choice = int(
                re.search(r"Choice:?[\n\s]*\[?(\d+)\]?", response, re.IGNORECASE).group(1))
        except:
            try:
                action.action_choice = int(
                    re.search(r"(\d+)(?!.*\d)", response, re.DOTALL).group(1))
            except:
                action.action_choice = -1  # code for cannot match any number
                return action

        if action.action_choice > 0 and action.action_choice < len(options):
            action_content = options[action.action_choice]
            if if_remember and "Move-" in action_content: # only remember movement actions, not answer actions
                self.update_history(image, options[action.action_choice])
        else:
            action.action_choice = -2  # code for option out of range

        return action

    def update_history(self, image, action):
        # Ensure that self.images and self.actions are always of the same length
        self.images.append(image)
        self.actions.append([action, None])
        if len(self.images) > self.max_image_history:
            self.images = self.images[-self.max_image_history:]
            self.actions = self.actions[-self.max_image_history:]

    def update_feedback(self, feedback):
        if not self.actions:
            raise ValueError("No action in history to update feedback for.")
        if self.actions[-1][1] is not None: # already has feedback
            raise ValueError("The last action already has feedback, cannot update with new feedback.")
        # act[i] --> Env --> obs[i+1], feedback[i]
        self.actions[-1][1] = feedback
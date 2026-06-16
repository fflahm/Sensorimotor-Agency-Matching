import re
import os

from openai import OpenAI

from utils import load_image
from envs import FEEDBACK_REGISTRY
from action import Action
from agent import AgentBase
from prompts import STEP_DESCS

class AgentStatic(AgentBase):
    def __init__(self, generator, max_image_history, action_list, log_file=None) -> None:
        super().__init__(generator, log_file)
        self.max_image_history = max_image_history
        self.action_list = action_list # for reconstructing the trajectory

    def load_static_history(self, action_history, image_dir):
        self.images = []
        self.actions = []

        for item in action_history:
            if item["type"] != "Move":
                continue

            img = load_image(os.path.join(image_dir, item["obs"]))
            self.images.append(img)
            self.actions.append([self.action_list[item["number"]], FEEDBACK_REGISTRY[item["feedback"]]])

        if item["type"] != "Move":
            self.image_curr = load_image(os.path.join(image_dir, item["obs"]))
        else:
            self.image_curr = None

        if len(self.images) > self.max_image_history:
            self.images = self.images[-self.max_image_history:]
            self.actions = self.actions[-self.max_image_history:]

    def act(self, prompt_prefix, prompt_suffix, options_available):
        # options_available: for constructing the options string in the prompt
        self.options = options_available
        # Initialize input buffer (self.inputs)
        self.init_message() 

        # Prepare the prompt with instruction
        self.append_text(f"{prompt_prefix}\n")

        self.append_history()

        options_string = "\n".join([f"{i}. {option}" for i, option in enumerate(options_available) if i > 0])
        step_desc=STEP_DESCS["last"]
        self.append_text(
            f"\n\n{prompt_suffix.format(options=options_string, step_desc=step_desc)}")
        self.print_message()

        result = self.generate()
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
        return action
from openai import OpenAI
import numpy as np
import time
import random
from utils import encode_image

class APIGenerator:
    def __init__(self, model):
        self.model = model
        self.api_key = "Your-API-Key"
        self.base_url = "Your-Base-URL"
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(self, inputs, num_options):
        # Organize the inputs (text and image list) into a payload
        messages = [{"role": "user", "content": []}]

        for item in inputs:
            if type(item) == str:
                messages[-1]["content"].append({"type": "text", "text": item})
            elif type(item) == np.ndarray:
                messages[-1]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(item)}"}})

        def send_request(messages):
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0
            )
            finish_reason = completion.choices[0].finish_reason
            if finish_reason == "length":
                print(f"Warning: Response was truncated because it exceeded 512 tokens.")
            answer = completion.choices[0].message.content
            return answer

        for i in range(10):  # Retry up to 10 times in case of network failure
            try:
                answer = send_request(messages)
                break
            except Exception as e:
                print("Exception:", e)
                time.sleep(5)
        else:
            raise Exception("Failed to get response from the model.")

        return answer
    
class RandomGenerator:
    def __init__(self):
        return

    def generate(self, inputs, num_options):
        # Randomly choose an action from the options
        action_number = random.randint(1, num_options)
        return f"Choice: [{action_number}]"
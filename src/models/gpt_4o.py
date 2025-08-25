from src.models.model_base import ModelBase
import os
import json
import re
from openai import OpenAI
import time

API_KEY = "[YOUR_API_KEY]"
BATCH_INPUT_PATH = "./dev/batch_input_file.jsonl"
BATCH_OUTPUT_PATH = "./dev/batch_outputput_file.jsonl"

class GPT4o(ModelBase):
    def __init__(self):
        super().__init__('gpt-4o')

        self.client = OpenAI(api_key=API_KEY)
        self.id = 0

    def setup(self):
        pass

    def generate_response(self, system_message, user_prompts):
        self.id = 0

        self.make_batch(system_message, user_prompts)
        batch = self.create_batch()
        self.polling_result(batch)

        return self.process_result()

    def make_batch(self, system_message, user_prompts):
        with open(BATCH_INPUT_PATH, "w") as file:
            for idx, user_prompt in enumerate(user_prompts):
                entry = self.make_entry(system_message, user_prompt)
                file.write(json.dumps(entry) + "\n")

    def make_entry(self, system_message, user_prompt):
        self.id += 1

        return {
            "custom_id": f"case-{self.id}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0,
                "max_tokens": 2048,
                "top_p": 1,
                "frequency_penalty": 0,
                "presence_penalty": 0
            }
        }
    
    def create_batch(self):
        # Upload the JSONL file
        batch_input_file = self.client.files.create(file=open(BATCH_INPUT_PATH, "rb"), purpose="batch")
        batch_input_file_id = batch_input_file.id

        # Create the batch
        batch = self.client.batches.create(
            input_file_id=batch_input_file_id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"description": "archehr batch"}
        )

        print(f"Batch created with ID: {batch.id}")

        return batch

    def polling_result(self, batch):
        batch_id = batch.id
        # Polling for batch results
        while True:
            status = self.client.batches.retrieve(batch_id).status
            if status == "completed":
                output_file = self.client.files.content(self.client.batches.retrieve(batch_id).output_file_id)
                with open(BATCH_OUTPUT_PATH, "w") as out_file:
                    out_file.write(output_file.text)
                print("Batch processing complete. Results saved to:", BATCH_OUTPUT_PATH)
                break
            elif status in ["failed", "cancelled", "expired"]:
                print("Batch processing failed with status:", status)
                break
            else:
                print("Batch status:", self.client.batches.retrieve(batch_id).request_counts)
                time.sleep(30)  # Poll every 30 seconds

    def process_result(self):
        with open(BATCH_OUTPUT_PATH, "r") as file:
            batch_output = [json.loads(line) for line in file]

            return [result["response"]["body"]["choices"][0]["message"]["content"].strip() for result in batch_output]
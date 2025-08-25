from src.models.model_base import ModelBase
import transformers
import torch
from transformers import Gemma3ForConditionalGeneration, AutoProcessor

CACHE_DIR = "/nvme1/jongmyung/.cache/huggingface/transformers"

class Gemma3(ModelBase):
    def __init__(self):
        super().__init__('gemma-3-27b-it')

        self.model_id = 'google/gemma-3-27b-it'
        self.tokenizer = None
        self.model = None
        self.processor = None

    def setup(self):
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_id, device_map="auto", cache_dir=CACHE_DIR
        ).eval()

        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def generate_response(self, system_message, user_prompts):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_message}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompts[0]}]},
        ]

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(self.model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False)
            generation = generation[0][input_len:]

        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return [decoded]

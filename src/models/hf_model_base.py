from src.models.model_base import ModelBase
import transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# CACHE_DIR = "/home02/d002a03/.cache/huggingface/hub"
CACHE_DIR = "/home02/d002a03/yein/workspace/diba/models"

class HFModelBase(ModelBase):
    def __init__(self, model_name, model_id):
        super().__init__(model_name)

        self.model_id = model_id
        self.pipeline = None
        self.tokenizer = None
        self.model = None

    def setup(self):
        
        # 모델 및 토크나이저 설정
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, cache_dir=CACHE_DIR, padding_side="left")

        # 모델 로드
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            cache_dir=CACHE_DIR
        )

    def generate_response(self, system_message, user_prompts):
        messages = [
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt},
            ] for user_prompt in user_prompts
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True
        )
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs["attention_mask"].to(self.model.device)

        outputs = self.model.generate(
            input_ids,
            max_new_tokens=2048,
            attention_mask=attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.1,
            top_p=0.9
        )

        response = [output[input_ids[idx].shape[-1]:] for idx, output in enumerate(outputs)]

        return self.tokenizer.batch_decode(response, skip_special_tokens=True)
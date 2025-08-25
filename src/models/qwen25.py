from src.models.hf_model_base import HFModelBase


class Qwen25(HFModelBase):
    def __init__(self):
        super().__init__('Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-7B-Instruct')
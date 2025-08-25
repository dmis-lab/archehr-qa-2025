from src.models.hf_model_base import HFModelBase


class Qwq(HFModelBase):
    def __init__(self):
        super().__init__('QwQ-32b', 'Qwen/QwQ-32B')
from src.models.hf_model_base import HFModelBase


class Llama33(HFModelBase):
    def __init__(self):
        super().__init__('llama-3.3-70b', 'meta-llama/Llama-3.3-70B-Instruct')
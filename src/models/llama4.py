from src.models.hf_model_base import HFModelBase


class Llama4(HFModelBase):
    def __init__(self):
        super().__init__('Llama-4-Scout-17B-16E-Instruct', 'meta-llama/Llama-4-Scout-17B-16E-Instruct')
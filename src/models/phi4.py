from src.models.hf_model_base import HFModelBase


class Phi4(HFModelBase):
    def __init__(self):
        super().__init__('phi4', 'microsoft/phi-4')
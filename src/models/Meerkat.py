from src.models.hf_model_base import HFModelBase


class Meerkat(HFModelBase):
    def __init__(self):
        super().__init__('Llama-3.3-70B-Instruct-3ep-bs64-lr5e-6', '/home02/d002a03/yein/workspace/diba/models/Llama-3.3-70B-Instruct-3ep-bs64-lr5e-6')
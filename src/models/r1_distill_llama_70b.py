from src.models.hf_model_base import HFModelBase


class R1DistillLlama70b(HFModelBase):
    def __init__(self):
        super().__init__('r1-distill-llama-70b', 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B')
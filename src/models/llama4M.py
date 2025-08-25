from src.models.hf_model_base import HFModelBase
from src.models.vllm_model_base import VLLMModelBase


class Llama4M(HFModelBase):
    def __init__(self):
        super().__init__('Llama-4-Maverick-17B-128E-Instruct', 'meta-llama/Llama-4-Maverick-17B-128E-Instruct')

class vllmLlama4M(VLLMModelBase):
    def __init__(self):
        super().__init__(
            model_id="meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            tensor_parallel_size=4,
            dtype="bfloat16",
            max_seq_len_to_capture=4096,
            max_model_len=11000,
            sampling_kwargs={
                "temperature": 0.1,
                "top_p": 0.9,
                "max_tokens": 2048,
            }
        )

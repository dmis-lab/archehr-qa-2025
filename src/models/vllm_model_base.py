from src.models.model_base import ModelBase
from vllm import LLM, SamplingParams


class VLLMModelBase(ModelBase):
    """
    ModelBase implementation using vLLM for efficient inference across multiple GPUs.
    """
    def __init__(self, model_id, tensor_parallel_size=4, dtype="bfloat16",
                 max_seq_len_to_capture=4096, max_model_len=11000,
                 sampling_kwargs=None):
        super().__init__(model_id)
        self.model_id = model_id
        self.tensor_parallel_size = tensor_parallel_size
        self.dtype = dtype
        self.max_seq_len_to_capture = max_seq_len_to_capture
        self.max_model_len = max_model_len
        # Default sampling parameters
        self.sampling_kwargs = sampling_kwargs or {
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": 2048,
        }
        self.llm = None

    def setup(self):
        """
        Load the vLLM engine with the specified configuration.
        """
        self.llm = LLM(
            model=self.model_id,
            dtype=self.dtype,
            enforce_eager=False,
            trust_remote_code=True,
            tensor_parallel_size=self.tensor_parallel_size,
            max_seq_len_to_capture=self.max_seq_len_to_capture,
            max_model_len=self.max_model_len,
            override_generation_config={
                "attn_temperature_tuning": True,
            }
        )

    def generate_response(self, system_message, user_prompts):
        """
        Generate responses for a batch of user prompts using vLLM's chat API.

        Args:
            system_message (str): The system-level instruction.
            user_prompts (List[str]): List of user prompt strings.

        Returns:
            List[str]: Generated text responses corresponding to each user prompt.
        """
        if self.llm is None:
            raise RuntimeError("vLLM engine not initialized. Call setup() first.")

        # Build a list of conversations
        conversations = []
        for prompt in user_prompts:
            conversations.append([
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ])

        # Prepare sampling parameters
        sampling_params = SamplingParams(
            temperature=self.sampling_kwargs.get("temperature", 0.1),
            top_p=self.sampling_kwargs.get("top_p", 0.9),
            max_tokens=self.sampling_kwargs.get("max_tokens", 2048),
        )

        # Invoke vLLM chat for the batch of conversations
        results = self.llm.chat(conversations, sampling_params)

        # Extract generated texts
        responses = []
        for result in results:
            # Each result may contain multiple partial outputs; take the first generation
            if result.outputs:
                text = result.outputs[0].text
            else:
                text = ""
            responses.append(text.strip())

        return responses

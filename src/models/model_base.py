from abc import ABC, abstractmethod

class ModelBase(ABC):
    def __init__(self, model_name = ''):
        self.model_name = model_name

    @abstractmethod
    def setup(self):
        pass

    @abstractmethod
    def generate_response(self, system_message, user_prompts):
        pass

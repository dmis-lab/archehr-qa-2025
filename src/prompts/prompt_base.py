from abc import ABC, abstractmethod


class PromptBase(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def generate(data):
        pass
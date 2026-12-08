from typing import List, Union

from textgrad import model as _upstream
from textgrad.engine import EngineLM
from textgrad.variable import Variable

from .autograd import LLMCall
from .config import resolve_engine


class BlackboxLLM(_upstream.BlackboxLLM):
    def __init__(self, engine: Union[EngineLM, str] = None, system_prompt: Union[Variable, str] = None):
        super().__init__(engine=resolve_engine(engine), system_prompt=system_prompt)
        self.llm_call = LLMCall(self.engine, self.system_prompt)

    def batch_forward(self, inputs: List[Variable]) -> List[Variable]:
        """
        Perform multiple LLM calls using the engine's batch API.

        :param inputs: Input variables sent to the language model.
        :return: Generated response variables in the same order as inputs.
        """
        return self.llm_call.batch_forward(inputs)

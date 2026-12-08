from typing import List, Union

from textgrad import logger
from textgrad.engine import EngineLM
from textgrad.optimizer import optimizer as _upstream
from textgrad.optimizer.optimizer import Optimizer, get_gradient_and_context_text  # noqa: F401
from textgrad.optimizer.optimizer_prompts import OPTIMIZER_SYSTEM_PROMPT, construct_tgd_prompt
from textgrad.variable import Variable

from ..config import resolve_engine, validate_engine_or_get_default


class TextualGradientDescent(_upstream.TextualGradientDescent):
    def __init__(self, parameters: List[Variable], verbose: int = 0, engine: Union[EngineLM, str] = None,
                 *args, **kwargs):
        super().__init__(parameters, verbose, resolve_engine(engine), *args, **kwargs)


class TextualGradientDescentwithMomentum(_upstream.TextualGradientDescentwithMomentum):
    def __init__(self,
                 engine: Union[str, EngineLM],
                 parameters: List[Variable],
                 momentum_window: int = 0,
                 constraints: List[str]=None,
                 new_variable_tags: List[str]=None,
                 in_context_examples: List[str]=None,
                 optimizer_system_prompt: str=OPTIMIZER_SYSTEM_PROMPT):
        # The upstream initialiser returns a ``TextualGradientDescent`` when
        # ``momentum_window == 0``, which raises ``TypeError`` (``__init__`` must
        # return None), so it is not called.
        Optimizer.__init__(self, parameters)

        if new_variable_tags is None:
            new_variable_tags = ["<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"]

        self.engine = validate_engine_or_get_default(engine)

        # Each item in the momentum storage will include past value and the criticism.
        # ``momentum_window == 0`` degrades to plain TGD behaviour (no past values are
        # added to the prompt).
        self.momentum_storage = [[] for _ in range(len(parameters))]
        self.momentum_window = momentum_window
        self.do_momentum = momentum_window > 0
        self.constraints = constraints if constraints is not None else []
        self.do_constrained = (len(self.constraints) > 0)
        self.optimizer_system_prompt = optimizer_system_prompt.format(new_variable_start_tag=new_variable_tags[0], new_variable_end_tag=new_variable_tags[1])
        self.new_variable_tags = new_variable_tags
        self.in_context_examples = in_context_examples if in_context_examples is not None else []
        self.do_in_context_examples = (len(self.in_context_examples) > 0)

        logger.info(f"TextualGradientDescent initialized with momentum window: {momentum_window}")

    def _update_prompt(self, variable: Variable, momentum_storage_idx: int):
        past_values = ""

        past_n_steps = self.momentum_storage[momentum_storage_idx]
        for i, step_info in enumerate(past_n_steps):
            past_values += f"\n{variable.get_role_description()} at Step {i + 1}: {step_info['value']}.\n"

        optimizer_information = {
            "variable_desc": variable.get_role_description(),
            "variable_value": variable.value,
            "variable_grad": variable.get_gradient_text(),
            "variable_short": variable.get_short_value(),
            "constraint_text": self.constraint_text,
            "past_values": past_values,
            "new_variable_start_tag": self.new_variable_tags[0],
            "new_variable_end_tag": self.new_variable_tags[1],
            "in_context_examples": "\n".join(self.in_context_examples)
        }

        prompt = construct_tgd_prompt(do_momentum=(self.do_momentum and (past_values != "")),
                                      do_constrained=self.do_constrained,
                                      do_in_context_examples=(self.do_in_context_examples and (len(self.in_context_examples) > 0)),
                                      **optimizer_information)

        logger.info(f"TextualGradientwithMomentum prompt for update", extra={"prompt": prompt})
        return prompt

    def _update_momentum_storage(self, variable: Variable, momentum_storage_idx: int):
        if not self.do_momentum:
            return
        super()._update_momentum_storage(variable, momentum_storage_idx)

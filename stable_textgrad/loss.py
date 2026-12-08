from typing import List, Union

from textgrad import loss as _upstream
from textgrad.autograd import Module
from textgrad.config import SingletonBackwardEngine
from textgrad.engine import EngineLM
from textgrad.loss import ImageQALoss, MultiChoiceTestTime  # noqa: F401
from textgrad.variable import Variable

from .autograd import FormattedLLMCall, FormattedLLMCallProposal, LLMCall
from .config import resolve_engine
from .engine import get_engine


class TextLoss(_upstream.TextLoss):
    def __init__(self,
                 eval_system_prompt: Union[Variable, str],
                 engine: Union[EngineLM, str] = None):
        super().__init__(eval_system_prompt, engine=resolve_engine(engine))
        self.llm_call = LLMCall(self.engine, self.eval_system_prompt)


class WeightedTextLoss(Module):

    def __init__(
            self,
            evaluation_instruction: Variable,
            role_descriptions: List[str],
            engine: Union[EngineLM, str] = None,
            system_prompt: Variable = None,
    ):
        super().__init__()
        self.evaluation_instruction = evaluation_instruction
        if ((engine is None) and (SingletonBackwardEngine().get_engine() is None)):
            raise Exception("No engine provided. Either provide an engine as the argument to this call, or use `textgrad.set_backward_engine(engine)` to set the backward engine.")
        elif engine is None:
            engine = SingletonBackwardEngine().get_engine()
        if isinstance(engine, str):
            engine = get_engine(engine)
        self.engine = engine
        self.role_descriptions = role_descriptions
        if system_prompt:
            self.system_prompt = system_prompt
        else:
            self.system_prompt = Variable("You are an evaluation system that compares two variables.",
                                            requires_grad=False,
                                            role_description="system prompt for the evaluation")
        format_string_items = ["{{instruction}}"]
        for role_description in role_descriptions:
            format_string_items.append(f"**{role_description}**: {{{role_description}}}")
        format_string = "\n".join(format_string_items)
        self.format_string = format_string.format(instruction=self.evaluation_instruction, **{role_description: "{"+role_description+"}" for role_description in role_descriptions})
        self.fields = {"instruction": self.evaluation_instruction, **{role_description: None for role_description in role_descriptions}}
        self.formatted_llm_call = FormattedLLMCallProposal(engine=self.engine,
                                                   format_string=self.format_string,
                                                   fields=self.fields,
                                                   system_prompt=self.system_prompt)

    def forward(self, inputs: List[Variable]):
        for role_description, var in zip(self.role_descriptions, inputs):
            var.set_role_description(role_description)
        inputs_call = {"instruction": self.evaluation_instruction,
                       **{role_description: var for role_description, var in zip(self.role_descriptions, inputs)}}
        return self.formatted_llm_call(inputs=inputs_call,
                                       response_role_description=f"evaluation of the a prediction")

    def batch_forward(self, inputs_list: List[List[Variable]]) -> List[Variable]:
        inputs_call_list = []
        for inputs in inputs_list:
            for role_description, var in zip(self.role_descriptions, inputs):
                var.set_role_description(role_description)
            inputs_call_list.append({
                "instruction": self.evaluation_instruction,
                **{rd: var for rd, var in zip(self.role_descriptions, inputs)}
            })
        return self.formatted_llm_call.batch_forward(
            inputs_list=inputs_call_list,
            response_role_description="evaluation of the a prediction",
        )


class MultiFieldEvaluation(_upstream.MultiFieldEvaluation):
    def __init__(
        self,
        evaluation_instruction: Variable,
        role_descriptions: List[str],
        engine: Union[EngineLM, str] = None,
        system_prompt: Variable = None,
        **kwargs,
    ):
        # ``kwargs`` reaches the next upstream initialiser in the MRO (``parse_tags``
        # of MultiFieldTokenParsedEvaluation).
        super().__init__(
            evaluation_instruction=evaluation_instruction,
            role_descriptions=role_descriptions,
            engine=resolve_engine(engine),
            system_prompt=system_prompt,
            **kwargs,
        )
        self.formatted_llm_call = FormattedLLMCall(engine=self.engine,
                                                   format_string=self.format_string,
                                                   fields=self.fields,
                                                   system_prompt=self.system_prompt)

    def batch_forward(self, inputs_list: List[List[Variable]]) -> List[Variable]:
        inputs_call_list = []
        for inputs in inputs_list:
            for role_description, var in zip(self.role_descriptions, inputs):
                var.set_role_description(role_description)
            inputs_call_list.append({
                "instruction": self.evaluation_instruction,
                **{rd: var for rd, var in zip(self.role_descriptions, inputs)}
            })
        return self.formatted_llm_call.batch_forward(
            inputs_list=inputs_call_list,
            response_role_description="evaluation of the a prediction",
        )


class MultiFieldTokenParsedEvaluation(MultiFieldEvaluation, _upstream.MultiFieldTokenParsedEvaluation):
    def __init__(
        self,
        evaluation_instruction: Variable,
        role_descriptions: List[str],
        engine: Union[EngineLM, str] = None,
        system_prompt: Variable = None,
        parse_tags: List[str] = None,
    ):
        super().__init__(
            evaluation_instruction=evaluation_instruction,
            role_descriptions=role_descriptions,
            engine=engine,
            system_prompt=system_prompt,
            parse_tags=parse_tags,
        )

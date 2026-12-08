from typing import List

from textgrad import logger
from textgrad.autograd import llm_ops as _upstream
from textgrad.autograd.function import BackwardContext
from textgrad.defaults import VARIABLE_OUTPUT_DEFAULT_ROLE
from textgrad.engine import EngineLM
from textgrad.variable import Variable

from ..config import resolve_engine


class LLMCall(_upstream.LLMCall):
    def __init__(self, engine: EngineLM, system_prompt: Variable = None):
        super().__init__(resolve_engine(engine), system_prompt)

    def batch_forward(
            self,
            input_variables: List[Variable],
            response_role_description: str = VARIABLE_OUTPUT_DEFAULT_ROLE,
    ) -> List[Variable]:
        """Run multiple plain LLM calls using the engine's batch API."""
        if not hasattr(self.engine, "batch_generate"):
            raise NotImplementedError(
                f"{self.engine.__class__.__name__} "
                "does not support batch generation."
            )

        prompts = [
            input_variable.value
            for input_variable in input_variables
        ]
        system_prompt_value = (
            self.system_prompt.value
            if self.system_prompt
            else None
        )

        response_texts = self.engine.batch_generate(
            prompts,
            system_prompt=system_prompt_value,
        )

        if len(response_texts) != len(input_variables):
            raise RuntimeError(
                "batch_generate returned an unexpected number of responses: "
                f"expected {len(input_variables)}, got {len(response_texts)}"
            )

        responses = []

        for prompt, response_text, input_variable in zip(
                prompts,
                response_texts,
                input_variables,
        ):
            predecessors = (
                [self.system_prompt, input_variable]
                if self.system_prompt
                else [input_variable]
            )

            response = Variable(
                value=response_text,
                predecessors=predecessors,
                role_description=response_role_description,
            )

            response.set_grad_fn(
                BackwardContext(
                    backward_fn=self.backward,
                    response=response,
                    prompt=prompt,
                    system_prompt=system_prompt_value,
                )
            )

            responses.append(response)

        return responses


class FormattedLLMCall(_upstream.FormattedLLMCall, LLMCall):
    def batch_forward(
            self,
            inputs_list: List[dict[str, Variable]],
            response_role_description: str = VARIABLE_OUTPUT_DEFAULT_ROLE,
    ) -> List[Variable]:
        """Run multiple formatted LLM calls using the engine's batch API."""
        formatted_prompts = []
        input_vars_list = []

        for inputs in inputs_list:
            assert set(inputs.keys()) == set(self.fields.keys()), (
                f"Expected fields {self.fields.keys()} but got {inputs.keys()}"
            )

            input_vars_list.append(list(inputs.values()))
            formatted_prompts.append(
                self.format_string.format(
                    **{key: variable.value for key, variable in inputs.items()}
                )
            )

        if not hasattr(self.engine, "batch_generate"):
            raise NotImplementedError(
                f"{self.engine.__class__.__name__} does not support batch generation."
            )

        system_prompt_value = (
            self.system_prompt.value if self.system_prompt else None
        )

        response_texts = self.engine.batch_generate(
            formatted_prompts,
            system_prompt=system_prompt_value,
        )

        if len(response_texts) != len(formatted_prompts):
            raise RuntimeError(
                "batch_generate returned an unexpected number of responses: "
                f"expected {len(formatted_prompts)}, got {len(response_texts)}"
            )

        responses = []
        for prompt, text, input_variables in zip(
                formatted_prompts,
                response_texts,
                input_vars_list,
        ):
            predecessors = (
                [self.system_prompt, *input_variables]
                if self.system_prompt
                else input_variables
            )

            response = Variable(
                value=text,
                predecessors=predecessors,
                role_description=response_role_description,
            )
            response.set_grad_fn(
                BackwardContext(
                    backward_fn=self.backward,
                    response=response,
                    prompt=prompt,
                    system_prompt=system_prompt_value,
                )
            )
            responses.append(response)

        return responses


class FormattedLLMCallProposal(FormattedLLMCall):
    def __init__(
            self,
            engine: EngineLM,
            format_string: str,
            fields: dict[str, str],
            system_prompt: Variable = None,
    ):
        """This class is responsible for handling the formatting of the input before calling the LLM.
        It inherits from the FormattedLLMCall class and reuses its backward function.

        :param engine: The engine to use for the LLM call.
        :type engine: EngineLM
        :param format_string: The format string to use for the input. For instance, "The capital of {country} is {capital}". For a format string like this, we'll expect to have the fields dictionary to have the keys "country" and "capital". Similarly, in the forward pass, we'll expect the input variables to have the keys "country" and "capital".
        :type format_string: str
        :param fields: The fields to use for the format string. For the above example, this would be {"country": {}, "capital": {}}. This is currently a dictionary in case we'd want to inject more information later on.
        :type fields: dict[str, str]
        :param system_prompt: The system prompt to use for the LLM call. Default value depends on the engine.
        :type system_prompt: Variable, optional
        """
        super().__init__(
            engine=engine,
            format_string=format_string,
            fields=fields,
            system_prompt=system_prompt,
        )
        self.format_string = format_string
        self.fields = fields

    def forward(self,
                inputs: dict[str, Variable],
                response_role_description: str = VARIABLE_OUTPUT_DEFAULT_ROLE) -> Variable:
        """The LLM call with formatted strings.
        This function will call the LLM with the input and return the response, also register the grad_fn for backpropagation.

        :param inputs: Variables to use for the input. This should be a mapping of the fields to the variables.
        :type inputs: dict[str, Variable]
        :param response_role_description: Role description for the response variable, defaults to VARIABLE_OUTPUT_DEFAULT_ROLE
        :type response_role_description: str, optional
        :return: Sampled response from the LLM
        :rtype: Variable
        """
        # First ensure that all keys are present in the fields
        assert set(inputs.keys()) == set(
            self.fields.keys()), f"Expected fields {self.fields.keys()} but got {inputs.keys()}"

        input_variables = list(inputs.values())

        # Now format the string
        formatted_input_string = self.format_string.format(**{k: inputs[k].value for k in inputs.keys()})

        # TODO: Should we allow default roles? It will make things less performant.
        system_prompt_value = self.system_prompt.value if self.system_prompt else None

        # Make the LLM Call
        response_text = self.engine(formatted_input_string, system_prompt=system_prompt_value)

        # Create the response variable
        response = Variable(
            value=response_text,
            predecessors=[self.system_prompt, *input_variables] if self.system_prompt else [*input_variables],
            role_description=response_role_description
        )

        logger.info(f"LLMCall function forward", extra={
            "text": f"System:{system_prompt_value}\nQuery: {formatted_input_string}\nResponse: {response_text}"})

        # Populate the gradient function, using a container to store the backward function and the context
        response.set_grad_fn(BackwardContext(backward_fn=self.backward,
                                             response=response,
                                             prompt=formatted_input_string,
                                             system_prompt=system_prompt_value))

        return response


class LLMCall_with_in_context_examples(_upstream.LLMCall_with_in_context_examples, LLMCall):
    pass

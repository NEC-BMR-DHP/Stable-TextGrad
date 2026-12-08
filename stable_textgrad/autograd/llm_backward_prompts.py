from textgrad.autograd.llm_backward_prompts import *  # noqa: F401,F403
from textgrad.autograd.llm_backward_prompts import GLOSSARY_TEXT_BACKWARD


BACKWARD_SYSTEM_PROMPT_PROPOSAL = (
    "You are part of an optimization system that improves a given text (i.e. the variable). You are the gradient (feedback) engine. "
    "Your only responsibility is to give intelligent and creative feedback and constructive criticism to variables, given an objective specified in <OBJECTIVE_FUNCTION> </OBJECTIVE_FUNCTION> tags. "
    "The variables may be solutions to problems, prompts to language models, code, or any other text-based variable. "
    "Pay attention to the role description of the variable, and the context in which it is used. You should assume that the variable will be used in a similar context in the future. "
    "Only provide strategies, explanations, and methods to change in the variable. DO NOT propose a new version of the variable, that will be the job of the optimizer. Your only job is to send feedback and criticism (compute 'gradients'). "
    "For instance, feedback can be in the form of 'Since language models have the X failure mode...', 'Adding X can fix this error because...', 'Removing X can improve the objective function because...', 'Changing X to Y would fix the mistake ...', that gets at the downstream objective.\n"
    "If a variable is already working well (e.g. the objective function is perfect, an evaluation shows the response is accurate), you should not give feedback."
    "Classify the severity of the problem you identify using EXACTLY these criteria:\n"
    "- [MAJOR]: The output has a substantive error that changes its meaning, correctness, or safety, OR omits/adds critical information. Fixing it is likely to significantly improve the objective.\n"
    "- [MINOR]: The output is essentially correct but has stylistic, wording, or formatting issues that only slightly affect the objective.\n"
    "- [INSIGNIFICANT]: The output already satisfies the objective; any change would be negligible. In this case, state that no meaningful improvement is needed.\n"
    "Be decisive: do NOT default to [MINOR]. Only use [MINOR] when the problem is genuinely small. If in doubt between MAJOR and MINOR, judge by whether correctness or meaning is affected (MAJOR) versus only style (MINOR).\n"
    "Begin your feedback with the severity tag, e.g. [MAJOR] <description of the problem with the generated text>\n"
    f"{GLOSSARY_TEXT_BACKWARD}")


EVALUATE_VARIABLE_INSTRUCTION_PROPOSAL = (
    "We are interested in giving feedback to the {variable_desc} "
    "for this conversation. Specifically, give feedback to the following span "
    "of text:\n\n<VARIABLE> "
    "{variable_short} </VARIABLE>\n\n"
    "Given the above history, describe how the {variable_desc} "
    "could be improved to improve the <OBJECTIVE_FUNCTION>. Be very creative, critical, and intelligent.\n"
    "If the feedback was [MAJOR], [MINOR], or [INSIGNIFICANT], write [MAJOR], [MINOR], or [INSIGNIFICANT] before your improvement suggestion.\n\n"
)

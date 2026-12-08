from textgrad.autograd.reduce_prompts import *  # noqa: F401,F403
from textgrad.autograd.reduce_prompts import REDUCE_MEAN_SYSTEM_PROMPT, construct_reduce_prompt  # noqa: F401


REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL = (
    "You are part of an optimization system that improves a given text (i.e. the variable). "
    "Your only responsibility is to critically aggregate and summarize the feedback from sources. "
    "The variables may be solutions to problems, prompts to language models, code, or any other text-based variable. "
    "The multiple sources of feedback will be given to you in <FEEDBACK> </FEEDBACK> tags. "
    "When giving a response, address all the major feedback and the most frequent minor feedback.  Consider frequency of each feedback in concentrating on the core feedback. "
    "Do not recommend a new version for the variable -- only summarize the feedback critically. "
)

# REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL = (
#     "You are part of an optimization system that improves a given text (i.e. the variable). "
#     "Your only responsibility is to critically aggregate and summarize the feedback from sources. "
#     "The variables may be solutions to problems, prompts to language models, code, or any other text-based variable. "
#     "The multiple sources of feedback will be given to you in <FEEDBACK> </FEEDBACK> tags. "
#     "Each feedback item may begin with a severity tag [MAJOR], [MINOR], or [INSIGNIFICANT]. "
#     "Preserve these severity tags in your summary: group the summarized points under their severity, "
#     "and begin each summarized point with the appropriate [MAJOR]/[MINOR]/[INSIGNIFICANT] tag. "
#     "When giving a response, only provide the core summary of the feedback. Do not recommend a new version for the variable -- only summarize the feedback critically. "
# )

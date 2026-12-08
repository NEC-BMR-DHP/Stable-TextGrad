import os

from textgrad.engine import vllm as _upstream
from vllm import LLM, SamplingParams

from ..cache_utils import get_cache_dir, safe_file_name
from .base import CachedEngine, EngineLM, validate_temperature


class ChatVLLM(EngineLM, CachedEngine, _upstream.ChatVLLM):
    def __init__(
        self,
        model_string="meta-llama/Meta-Llama-3-8B-Instruct",
        system_prompt=_upstream.ChatVLLM.DEFAULT_SYSTEM_PROMPT,
        temperature=None,
        **llm_config,
    ):
        root = get_cache_dir()
        cache_path = os.path.join(root, safe_file_name(f"cache_vllm_{model_string}.db"))
        super().__init__(cache_path=cache_path)

        self.model_string = model_string
        self.system_prompt = system_prompt
        # Sampling temperature default; kept out of ``llm_config`` because that
        # is forwarded to the vLLM engine constructor, not to SamplingParams.
        self.default_temperature = validate_temperature(temperature)
        self.client = LLM(self.model_string, **llm_config)
        self.tokenizer = self.client.get_tokenizer()

    def generate(
        self, prompt, system_prompt=None, temperature=None, max_tokens=2000, top_p=0.99
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)
        cache_key = self._cache_key(sys_prompt_arg + prompt, temperature)
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        # The chat template ignores the system prompt;
        conversation = []
        if sys_prompt_arg:
            conversation = [{"role": "system", "content": sys_prompt_arg}]

        conversation += [{"role": "user", "content": prompt}]
        chat_str = self.tokenizer.apply_chat_template(conversation, tokenize=False)

        sampling_params = SamplingParams(
            temperature=temperature, max_tokens=max_tokens, top_p=top_p, n=1
        )

        response = self.client.generate([chat_str], sampling_params)
        response = response[0].outputs[0].text

        self._save_cache(cache_key, response)

        return response

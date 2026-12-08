import json
import os
import time
from typing import List, Optional, Union

from textgrad.engine import openai as _upstream
from openai import AzureOpenAI, OpenAI

from ..cache_utils import get_cache_dir, safe_file_name
from .base import CachedEngine, EngineLM, validate_temperature

OLLAMA_BASE_URL = _upstream.OLLAMA_BASE_URL

# Rate limit / retry settings used only for the "NGS" Azure OpenAI endpoint
# (i.e. when "ngs" is found in AZURE_OPENAI_API_BASE), which enforces a
# minimum interval between requests.
NGS_MAX_RETRIES = 5
_ngs_last_request_time = 0.0


class BaseOpenAIEngine(EngineLM, CachedEngine, _upstream.BaseOpenAIEngine):
    def __init__(
        self,
        cache_path: str,
        system_prompt: str,
        model_string: str,
        is_multimodal: bool = False,
        temperature: Optional[float] = None,
    ):
        super().__init__(cache_path=cache_path)
        self.system_prompt = system_prompt
        self.model_string = model_string
        self.is_multimodal = is_multimodal
        # Default sampling temperature for calls that do not specify one.
        self.default_temperature = validate_temperature(temperature)
        # When True, requests go through the NGS-specific rate limiter/retry logic
        # (enabled by AzureChatOpenAI when "ngs" is found in AZURE_OPENAI_API_BASE).
        self.use_ngs_rate_limit = False

    def _call_chat_completion(self, **create_kwargs):
        """Calls ``self.client.chat.completions.create``.

        If ``self.use_ngs_rate_limit`` is set (i.e. the NGS Azure OpenAI endpoint is
        being used), this enforces a minimum interval between requests and retries
        on failure, following the NGS API rate limit requirements.
        """
        if not self.use_ngs_rate_limit:
            return self.client.chat.completions.create(**create_kwargs)

        global _ngs_last_request_time
        last_exception = None
        for attempt in range(NGS_MAX_RETRIES):
            try:
                # Rate Limit control: ensure at least NGS_MIN_INTERVAL seconds between requests
                now = time.perf_counter()
                wait_time = NGS_MIN_INTERVAL - (now - _ngs_last_request_time)
                if wait_time > 0:
                    time.sleep(wait_time)

                _ngs_last_request_time = time.perf_counter()

                response = self.client.chat.completions.create(**create_kwargs)
                return response
            except Exception as e:
                last_exception = e
                if attempt == NGS_MAX_RETRIES - 1:
                    raise
                time.sleep(min(2 ** attempt, 30))
        raise last_exception

    def _generate_from_single_prompt(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature=None,
        max_tokens=2000,
        top_p=0.99,
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)

        cache_key = self._cache_key(sys_prompt_arg + prompt, temperature)
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        response = self.client.chat.completions.create(
            model=self.model_string,
            messages=[
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": prompt},
            ],
            frequency_penalty=0,
            presence_penalty=0,
            stop=None,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )

        response = response.choices[0].message.content
        self._save_cache(cache_key, response)
        return response

    def _generate_from_multiple_input(
        self,
        content: List[Union[str, bytes]],
        system_prompt=None,
        temperature=None,
        max_tokens=2000,
        top_p=0.99,
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        formatted_content = self._format_content(content)
        temperature = self._resolve_temperature(temperature)

        cache_key = self._cache_key(
            sys_prompt_arg + json.dumps(formatted_content), temperature
        )
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        response = self._call_chat_completion(
            model=self.model_string,
            messages=[
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": formatted_content},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )

        response_text = response.choices[0].message.content
        self._save_cache(cache_key, response_text)
        return response_text


class ChatOpenAI(BaseOpenAIEngine, _upstream.ChatOpenAI):
    def __init__(
        self,
        model_string: str = "gpt-3.5-turbo-0613",
        system_prompt: str = BaseOpenAIEngine.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        base_url: str = None,
        temperature: Optional[float] = None,
        **kwargs,
    ):
        """
        :param model_string:
        :param system_prompt:
        :param base_url: Used to support Ollama
        :param temperature: Default sampling temperature (None keeps TextGrad's
            deterministic default of 0).
        """
        root = get_cache_dir()
        cache_path = os.path.join(root, safe_file_name(f"cache_openai_{model_string}.db"))

        super().__init__(
            cache_path, system_prompt, model_string, is_multimodal, temperature=temperature
        )

        self.base_url = base_url

        if not base_url:
            if os.getenv("OPENAI_API_KEY") is None:
                raise ValueError(
                    "Please set the OPENAI_API_KEY environment variable if you'd like to use OpenAI models."
                )

            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif base_url and base_url == OLLAMA_BASE_URL:
            self.client = OpenAI(base_url=base_url, api_key="ollama")
        else:
            raise ValueError(
                "Invalid base URL provided. Please use the default OLLAMA base URL or None."
            )


class AzureChatOpenAI(BaseOpenAIEngine, _upstream.AzureChatOpenAI):
    def __init__(
        self,
        model_string="gpt-35-turbo",
        system_prompt=BaseOpenAIEngine.DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        temperature: Optional[float] = None,
        **kwargs,
    ):
        """
        Initializes an interface for interacting with Azure's OpenAI models.

        :param model_string: The model identifier for Azure OpenAI. Defaults to 'gpt-35-turbo'.
        :param system_prompt: The default system prompt to use when generating responses. Defaults to the default system prompt.
        :param is_multimodal: Whether this is a multimodal model. Defaults to False.
        :param temperature: Default sampling temperature for calls that do not
            specify one. ``None`` keeps TextGrad's deterministic default of 0.
        :param kwargs: Additional keyword arguments.

        Environment variables:
        - AZURE_OPENAI_API_KEY: The API key for authenticating with Azure OpenAI.
        - AZURE_OPENAI_API_BASE: The base URL for the Azure OpenAI API.
        - AZURE_OPENAI_API_VERSION: The API version to use. Defaults to '2023-07-01-preview' if not set.

        Raises:
            ValueError: If the AZURE_OPENAI_API_KEY environment variable is not set.
        """
        root = get_cache_dir()
        cache_path = os.path.join(
            root, safe_file_name(f"cache_azure_{model_string}.db")
        )  # Changed cache path to differentiate from OpenAI cache

        super().__init__(
            cache_path, system_prompt, model_string, is_multimodal, temperature=temperature
        )

        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2023-07-01-preview")
        if os.getenv("AZURE_OPENAI_API_KEY") is None:
            raise ValueError(
                "Please set the AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_BASE, and AZURE_OPENAI_API_VERSION environment variables if you'd like to use Azure OpenAI models."
            )

        azure_endpoint = os.getenv("AZURE_OPENAI_API_BASE")

        # NGS Azure OpenAI endpoint requires a minimum interval between requests.
        # Detect it via the "ngs" substring in AZURE_OPENAI_API_BASE and enable the
        # rate limiter/retry logic accordingly.
        if azure_endpoint and "ngs" in azure_endpoint.lower():
            self.use_ngs_rate_limit = True

        self.client = AzureOpenAI(
            api_version=api_version,
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=azure_endpoint,
            azure_deployment=model_string,
        )

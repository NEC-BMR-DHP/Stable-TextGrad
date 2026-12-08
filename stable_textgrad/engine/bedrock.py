import json
import os
from typing import Any, List, Optional, Union

from textgrad.engine import bedrock as _upstream
import boto3
from botocore.client import BaseClient
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage

from ..cache_utils import get_cache_dir, safe_file_name
from .base import CachedEngine, EngineLM, validate_temperature


# Path to .env; override with BEDROCK_ENV_FILE.
BEDROCK_ENV_FILE = os.getenv("BEDROCK_ENV_FILE", "")


def _create_bedrock_client_from_env() -> BaseClient:
    """Load `.env` and create a boto3 bedrock-runtime client."""
    if BEDROCK_ENV_FILE:
        load_dotenv(BEDROCK_ENV_FILE)
    else:
        from dotenv import find_dotenv
        found = find_dotenv(".env", usecwd=True)
        if found:
            load_dotenv(found)

    service_name = os.getenv("service_name", "bedrock-runtime")
    region_name = os.getenv("region_name", "ap-northeast-1")
    aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    aws_session_token = os.getenv("AWS_SESSION_TOKEN")

    if aws_access_key_id is None or aws_secret_access_key is None:
        raise ValueError(
            "Please set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
            f"(e.g. in {BEDROCK_ENV_FILE}) if you'd like to use Bedrock models."
        )

    return boto3.client(
        service_name=service_name,
        region_name=region_name,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
    )


class ChatBedrockEngine(EngineLM, CachedEngine, _upstream.ChatBedrockEngine):
    def __init__(
        self,
        bedrock_client: Optional[BaseClient] = None,
        model_string: str = "anthropic.claude-3-sonnet-20240229-v1:0",
        system_prompt: str = _upstream.ChatBedrockEngine.SYSTEM_PROMPT,
        is_multimodal: bool = False,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ):
        root = get_cache_dir()
        cache_path = os.path.join(root, safe_file_name(f"cache_bedrock_{model_string}.db"))
        super().__init__(cache_path=cache_path)

        # If no client is supplied, create one from .env.
        if bedrock_client is None:
            bedrock_client = _create_bedrock_client_from_env()

        # Default temperature for calls that omit it; None uses TextGrad's default of 0.
        self.default_temperature = validate_temperature(temperature)
        if self.default_temperature is not None:
            kwargs.setdefault("temperature", self.default_temperature)

        self.bedrock_client = bedrock_client
        self.client = ChatBedrock(
            client=bedrock_client,
            model_id=model_string,
            model_kwargs=kwargs,
        )
        self.kwargs = kwargs
        self.model_string = model_string
        self.system_prompt = system_prompt
        assert isinstance(self.system_prompt, str)
        self.is_multimodal = is_multimodal

    def _generate_from_single_prompt(self, prompt: str, system_prompt=None, temperature=None, max_tokens=2000, top_p=0.99):

        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)
        cache_key = self._cache_key(sys_prompt_arg + prompt, temperature)
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        chat_client = self._update_chat_client(temperature=temperature, max_tokens=max_tokens, top_p=top_p)

        messages = [SystemMessage(content=sys_prompt_arg), HumanMessage(content=prompt)]

        response = chat_client.invoke(messages)

        response_text = str(response.content)
        self._save_cache(cache_key, response_text)
        return response_text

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

        chat_client = self._update_chat_client(temperature=temperature, max_tokens=max_tokens, top_p=top_p)

        messages = [SystemMessage(content=sys_prompt_arg), HumanMessage(content=formatted_content)]

        response = chat_client.invoke(messages)

        response_text = str(response.content)
        self._save_cache(cache_key, response_text)
        return response_text

    def _update_chat_client(
        self,
        temperature,
        max_tokens,
        top_p,
    ) -> ChatBedrock:
        # Some Bedrock models (such as Claude 3.5/3.7/4) reject requests with both
        # temperature and top_p, so only send one.
        desired = {"max_tokens": max_tokens}
        if temperature is not None:
            desired["temperature"] = temperature
        elif top_p is not None:
            desired["top_p"] = top_p

        # Reuse the client if the kwargs have not changed.
        if all(self.kwargs.get(k, object()) == v for k, v in desired.items()):
            return self.client

        updated_kwargs = {
            k: v for k, v in self.kwargs.items() if k not in ("temperature", "top_p", "max_tokens")
        }
        updated_kwargs.update(desired)

        return ChatBedrock(
            client=self.bedrock_client,
            model_id=self.model_string,
            model_kwargs=updated_kwargs,
        )

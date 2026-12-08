import os
import argparse
from urllib.parse import urlparse

from dotenv import load_dotenv


# Default to the project root's .env regardless of the working directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ENV_FILE = os.path.join(PROJECT_ROOT, ".env")


def resolve_env_file(env_file=None):
    """Resolve env_file to an absolute path.

    - None or empty string: use the project root's .env.
    - Absolute path: use it as given.
    - Relative path: try the working directory first, then the project root.
    """
    if not env_file:
        return DEFAULT_ENV_FILE

    if os.path.isabs(env_file):
        return env_file

    if os.path.exists(env_file):
        return os.path.abspath(env_file)

    candidate = os.path.join(PROJECT_ROOT, env_file)
    return candidate if os.path.exists(candidate) else os.path.abspath(env_file)


def load_env(env_file=None, override=False):
    """Load .env and return the absolute path of the file that was loaded."""
    resolved = resolve_env_file(env_file)

    if not os.path.exists(resolved):
        raise FileNotFoundError(
            f"env file not found: {resolved} (default: {DEFAULT_ENV_FILE})"
        )

    load_dotenv(resolved, override=override)
    return resolved


# Read NGS API settings from the environment.
def ngs_api_config(ngs_env_file=DEFAULT_ENV_FILE, display=False, override=False):

    # Load .env.
    env_path = load_env(ngs_env_file, override=override)

    if display:
        print(f"[NGS] env file: {env_path}")
        azure_openai_api_base = os.getenv("AZURE_OPENAI_API_BASE")
        print(f"AZURE_OPENAI_API_BASE: {azure_openai_api_base}")
        azure_openai_api_key = os.getenv("AZURE_OPENAI_API_KEY")
        print(f"AZURE_OPENAI_API_KEY: {azure_openai_api_key}")
        azure_openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        print(f"AZURE_OPENAI_API_VERSION: {azure_openai_api_version}")

    return env_path

# Read Bedrock API settings from the environment.
def bedrock_api_config(bedrock_env_file=DEFAULT_ENV_FILE, display=False, override=False):

    # Load .env.
    env_path = load_env(bedrock_env_file, override=override)

    if display:
        print(f"[Bedrock] env file: {env_path}")
        print(f"service_name: {os.getenv('service_name')}")
        print(f"region_name: {os.getenv('region_name')}")
        print(f"AWS_ACCESS_KEY_ID: {os.getenv('AWS_ACCESS_KEY_ID')}")
        print(f"AWS_SECRET_ACCESS_KEY: {os.getenv('AWS_SECRET_ACCESS_KEY')}")

    return env_path

# Read Ollama API settings from the environment.
def ollama_api_config(ollama_env_file=DEFAULT_ENV_FILE, display=False, override=False):

    # Load .env.
    env_path = load_env(ollama_env_file, override=override)

    if display:
        print(f"[Ollama] env file: {env_path}")
        ollama_base_url = os.getenv("OLLAMA_BASE_URL")
        print(f"OLLAMA_BASE_URL: {ollama_base_url}")

    return env_path

# LiteLLM runs on an internal host. If HTTP_PROXY or HTTPS_PROXY is set
# (for example, in the docker-jupyter container), dspy.LM (LiteLLM/httpx)
# may try to reach it through a proxy that cannot connect. Add the host to NO_PROXY
# to connect directly, as the TextGrad LiteLLM engine does. Set LITELLM_BYPASS_PROXY=0
# to use the proxy explicitly.
def litellm_bypass_proxy_enabled():
    return os.getenv("LITELLM_BYPASS_PROXY", "1") not in ("0", "false", "False")


def bypass_proxy_for(url):
    """Add the URL's host to NO_PROXY and no_proxy, or return None if it has no host.

    Return the added hostname. urllib and httpx prefer lowercase no_proxy when both
    variables are set, so merge their entries and set both to preserve entries such
    as localhost that may appear in only one list.
    """
    host = urlparse(url or "").hostname
    if not host:
        return None
    entries = []
    for var in ("NO_PROXY", "no_proxy"):
        for entry in os.environ.get(var, "").split(","):
            entry = entry.strip()
            if entry and entry not in entries:
                entries.append(entry)
    if host not in entries:
        entries.append(host)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(entries)
    return host


# vllm (behind litellm)
def litellm_vllm_api_config(vllm_env_file=DEFAULT_ENV_FILE, display=False, override=False):
    # Read OpenAI-compatible vLLM API settings from the environment.
    env_path = load_env(vllm_env_file, override=override)

    # Configure the direct connection after loading LITELLM_BASE_URL from .env,
    # but before dspy.LM creates the client.
    bypassed = None
    if litellm_bypass_proxy_enabled():
        bypassed = bypass_proxy_for(os.getenv("LITELLM_BASE_URL"))

    if display:
        print(f"[LiteLLM/vLLM] env file: {env_path}")
        vllm_base_url = os.getenv("LITELLM_BASE_URL")
        print(f"LITELLM_BASE_URL: {vllm_base_url}")
        vllm_api_key = os.getenv("LITELLM_API_KEY")
        print(f"LITELLM_API_KEY: {vllm_api_key}")
        if bypassed:
            print(f"NO_PROXY: {os.environ['NO_PROXY']} ({bypassed} is reached directly; "
                  f"LITELLM_BYPASS_PROXY=0 to use the proxy)")

    return env_path


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Config keys for the NGS, Bedrock, Ollama, and Litellm vLLM APIs.")
    parser.add_argument("--ngs_env_file", type=str, default=DEFAULT_ENV_FILE, help="The config file for the NGS API.")
    parser.add_argument("--bedrock_env_file", type=str, default=DEFAULT_ENV_FILE, help="The config file for the Bedrock API.")
    parser.add_argument("--ollama_env_file", type=str, default=DEFAULT_ENV_FILE, help="The config file for the Ollama API.")
    parser.add_argument("--litellm_vllm_env_file", type=str, default=DEFAULT_ENV_FILE,
                        help="The config file for the vllm behind litellm API.")
    args = parser.parse_args()

    # NGS API environment variables
    ngs_api_config(args.ngs_env_file, display=True)

    # Bedrock API environment variables
    bedrock_api_config(args.bedrock_env_file, display=True)

    # Ollama API environment variables
    ollama_api_config(args.ollama_env_file, display=True)

    # LiteLLM API environment variables
    litellm_vllm_api_config(args.litellm_vllm_env_file, display=True)

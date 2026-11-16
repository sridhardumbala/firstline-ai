# src/firstline_ai/config.py
from pathlib import Path
try:
    from dotenv import load_dotenv
    repo_root = Path(__file__).resolve().parents[2]  # src/firstline_ai -> repo root
    load_dotenv(repo_root / ".env", override=True)
except Exception:
    pass

import os
from typing import Optional, Any

def _env_provider() -> str:
    return os.getenv("LLM_PROVIDER", "openai").lower()

def _env_model() -> str:
    # For Azure, this is the DEPLOYMENT NAME
    return os.getenv("LLM_MODEL", "gpt-4o-mini")

def _env_temperature() -> float:
    return float(os.getenv("LLM_TEMPERATURE", "0.0"))

def _env_timeout() -> float:
    return float(os.getenv("LLM_TIMEOUT", "30"))

def require_env(var_name: str) -> str:
    val = os.getenv(var_name)
    if not val:
        raise RuntimeError(f"{var_name} not set in environment")
    return val

def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    **kwargs: Any
):
    provider = (provider or _env_provider()).lower()
    model = model or _env_model()
    temperature = _env_temperature() if temperature is None else float(temperature)
    timeout = _env_timeout()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        _ = require_env("OPENAI_API_KEY")
        return ChatOpenAI(model=model, temperature=temperature, timeout=timeout, **kwargs)

    elif provider in ("azure", "azureopenai", "azure-openai"):
        from langchain_openai import AzureChatOpenAI
        api_key = require_env("AZURE_OPENAI_API_KEY")
        endpoint = require_env("AZURE_OPENAI_ENDPOINT")
        api_version = require_env("AZURE_OPENAI_API_VERSION")
        azure_deployment = model  # deployment name
        return AzureChatOpenAI(
            azure_deployment=azure_deployment,
            api_key=api_key,
            azure_endpoint=endpoint,
            openai_api_version=api_version,
            temperature=temperature,
            timeout=timeout,
            **kwargs,
        )

    elif provider == "bedrock":
        from langchain_community.chat_models import BedrockChat
        return BedrockChat(model_id=model, temperature=temperature, **kwargs)

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def get_llm_config():
    return {
        "provider": _env_provider(),
        "model": _env_model(),            # For Azure: deployment name
        "temperature": _env_temperature(),
        "timeout": _env_timeout(),
    }

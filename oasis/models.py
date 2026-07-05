# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
from __future__ import annotations

import os
from typing import Any, Dict, List

from camel.models import BaseModelBackend, ModelFactory
from camel.types import ModelPlatformType
from camel.utils import BaseTokenCounter

DEFAULT_LOCAL_MODEL_PLATFORM = "ollama"
DEFAULT_LOCAL_MODEL_TYPE = "qwen2.5:14b"

_LOCAL_PLATFORM_ALIASES = {
    "local": ModelPlatformType.OLLAMA,
    "ollama": ModelPlatformType.OLLAMA,
    "vllm": ModelPlatformType.VLLM,
    "lmstudio": ModelPlatformType.LMSTUDIO,
    "lm-studio": ModelPlatformType.LMSTUDIO,
    "openai-compatible": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
    "openai-compatible-model": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
}

_DEFAULT_LOCAL_URLS = {
    ModelPlatformType.OLLAMA: "http://localhost:11434/v1",
    ModelPlatformType.VLLM: "http://localhost:8000/v1",
    ModelPlatformType.LMSTUDIO: "http://localhost:1234/v1",
}

_LOCAL_TOKEN_COUNTER_PLATFORMS = {
    ModelPlatformType.OLLAMA,
    ModelPlatformType.VLLM,
    ModelPlatformType.LMSTUDIO,
    ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
}


class ApproximateTokenCounter(BaseTokenCounter):
    """Offline token counter for local OpenAI-compatible models.

    CAMEL defaults local backends to an OpenAI tiktoken counter, which may try
    to download tokenizer assets. This counter keeps local simulations from
    depending on network/certificate state. It intentionally overestimates a
    little by using unicode code points as token-like units.
    """

    def count_tokens_from_messages(self, messages: List[dict]) -> int:
        total = 0
        for message in messages:
            total += 4
            for value in message.values():
                if isinstance(value, list):
                    total += sum(len(self.encode(_content_part_text(item)))
                                 for item in value)
                else:
                    total += len(self.encode(str(value)))
        return total + 3

    def encode(self, text: str) -> List[int]:
        return [ord(char) for char in str(text)]

    def decode(self, token_ids: List[int]) -> str:
        chars = []
        for token_id in token_ids:
            try:
                chars.append(chr(int(token_id)))
            except (TypeError, ValueError, OverflowError):
                continue
        return "".join(chars)


def _content_part_text(item: Any) -> str:
    if isinstance(item, dict):
        if item.get("type") == "text":
            return str(item.get("text") or "")
        return str(item)
    return str(item)


def _parse_model_platform(platform: str) -> ModelPlatformType:
    normalized = platform.strip().lower()
    if normalized in _LOCAL_PLATFORM_ALIASES:
        return _LOCAL_PLATFORM_ALIASES[normalized]
    try:
        return ModelPlatformType(normalized)
    except ValueError as exc:
        supported = ", ".join(sorted(_LOCAL_PLATFORM_ALIASES))
        raise ValueError(
            f"Unsupported OASIS model platform: {platform!r}. "
            f"Supported local aliases: {supported}."
        ) from exc


def _default_url_for(platform: ModelPlatformType) -> str | None:
    if platform == ModelPlatformType.OLLAMA:
        return (os.environ.get("OLLAMA_BASE_URL")
                or _DEFAULT_LOCAL_URLS[platform])
    if platform == ModelPlatformType.VLLM:
        return os.environ.get("VLLM_BASE_URL") or _DEFAULT_LOCAL_URLS[platform]
    if platform == ModelPlatformType.LMSTUDIO:
        return (os.environ.get("LMSTUDIO_BASE_URL")
                or _DEFAULT_LOCAL_URLS[platform])
    return None


def create_default_model(
    model_platform: str | ModelPlatformType | None = None,
    model_type: str | None = None,
    url: str | None = None,
    model_config_dict: Dict[str, Any] | None = None,
    timeout: float | None = None,
) -> BaseModelBackend:
    r"""Create OASIS' default LLM backend.

    OASIS defaults to a local OpenAI-compatible Ollama model so simulations
    can run without an OpenAI API key. Override it with environment variables:

    - ``OASIS_MODEL_PLATFORM``: ``ollama`` (default), ``vllm``,
      ``lmstudio`` or ``openai-compatible-model``.
    - ``OASIS_MODEL_TYPE`` / ``OASIS_LOCAL_MODEL``: model name, default
      ``qwen2.5:14b``.
    - ``OASIS_MODEL_BASE_URL``: OpenAI-compatible base URL.
    - ``OASIS_MODEL_TEMPERATURE``: default ``0``.
    - ``OASIS_MODEL_MAX_TOKENS``: default ``2048``.
    - ``OASIS_MODEL_TIMEOUT`` / ``MODEL_TIMEOUT``: default ``300`` seconds.
    """

    platform_value = model_platform or os.environ.get(
        "OASIS_MODEL_PLATFORM", DEFAULT_LOCAL_MODEL_PLATFORM)
    platform = (platform_value if isinstance(platform_value, ModelPlatformType)
                else _parse_model_platform(platform_value))

    selected_model_type = (
        model_type or os.environ.get("OASIS_MODEL_TYPE")
        or os.environ.get("OASIS_LOCAL_MODEL") or DEFAULT_LOCAL_MODEL_TYPE)

    selected_url = url or os.environ.get("OASIS_MODEL_BASE_URL")
    if selected_url is None:
        selected_url = _default_url_for(platform)

    if model_config_dict is None:
        model_config_dict = {
            "temperature": float(os.environ.get("OASIS_MODEL_TEMPERATURE",
                                                "0")),
            "max_tokens": int(os.environ.get("OASIS_MODEL_MAX_TOKENS",
                                             "2048")),
        }

    selected_timeout = timeout
    if selected_timeout is None:
        selected_timeout = float(
            os.environ.get("OASIS_MODEL_TIMEOUT",
                           os.environ.get("MODEL_TIMEOUT", "300")))

    try:
        token_counter = (
            ApproximateTokenCounter()
            if platform in _LOCAL_TOKEN_COUNTER_PLATFORMS
            else None
        )
        return ModelFactory.create(
            model_platform=platform,
            model_type=selected_model_type,
            url=selected_url,
            model_config_dict=model_config_dict,
            token_counter=token_counter,
            timeout=selected_timeout,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to create the default local OASIS model. "
            "Make sure your local OpenAI-compatible server is running and the "
            "model is installed. For Ollama, run `ollama list` and set "
            "`OASIS_MODEL_TYPE` if needed."
        ) from exc

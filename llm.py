"""
Azure OpenAI client initialization and helper utilities.
Handles configuration, client creation, structured LLM generation, and error handling.
"""

import os
import json
from typing import Type, TypeVar, List, Dict, Any, Optional
from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAIError, APIConnectionError, RateLimitError, AuthenticationError
from pydantic import BaseModel, ValidationError

# Load environment variables from .env
load_dotenv()

T = TypeVar("T", bound=BaseModel)

_client: Optional[AzureOpenAI] = None


def get_deployment_name() -> str:
    """Retrieve the deployment model name from environment variables."""
    deployment = (
        os.getenv("AZURE_OPENAI_DEPLOYMENT")
        or os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
        or "gpt-4o"
    )
    return deployment


def get_llm_client() -> AzureOpenAI:
    """
    Initializes and returns the AzureOpenAI client.
    Raises ValueError if required environment variables are missing.
    """
    global _client
    if _client is not None:
        return _client

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

    if not endpoint:
        raise ValueError(
            "Missing environment variable: AZURE_OPENAI_ENDPOINT. "
            "Please check your .env file."
        )
    if not api_key:
        raise ValueError(
            "Missing environment variable: AZURE_OPENAI_API_KEY. "
            "Please check your .env file."
        )

    try:
        _client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            max_retries=2,
            timeout=45.0,
        )
        return _client
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Azure OpenAI client: {e}") from e


def call_structured_llm(
    messages: List[Dict[str, str]],
    response_model: Type[T],
    temperature: Optional[float] = 1.0,
) -> T:
    """
    Calls Azure OpenAI with structured output schema enforcement.
    Validates and returns an instance of response_model.

    Raises:
        RuntimeError: If API call fails or model output cannot be parsed.
        ValidationError: If the structured data violates Pydantic constraints.
    """
    client = get_llm_client()
    deployment = get_deployment_name()

    kwargs: Dict[str, Any] = {
        "model": deployment,
        "messages": messages,
        "response_format": response_model,
    }
    if temperature is not None and temperature != 1.0:
        kwargs["temperature"] = temperature

    try:
        # First attempt: Use official beta parse for guaranteed strict schema adhering
        try:
            completion = client.beta.chat.completions.parse(**kwargs)
        except OpenAIError as temp_err:
            if "temperature" in str(temp_err).lower() and "temperature" in kwargs:
                # Retry without explicit temperature if model restricts it
                kwargs.pop("temperature", None)
                completion = client.beta.chat.completions.parse(**kwargs)
            else:
                raise temp_err

        parsed = completion.choices[0].message.parsed
        if parsed is not None:
            # Ensure it is a verified instance
            if isinstance(parsed, response_model):
                return parsed
            return response_model.model_validate(parsed)
        
        # If parsed is None, fallback to raw message content parsing
        raw_content = completion.choices[0].message.content
        if raw_content:
            data = json.loads(raw_content)
            return response_model.model_validate(data)

        raise RuntimeError(f"Empty response received from LLM for model {response_model.__name__}.")

    except (AuthenticationError, RateLimitError, APIConnectionError) as api_err:
        raise RuntimeError(f"Azure OpenAI API Error: {api_err}") from api_err

    except ValidationError as val_err:
        raise RuntimeError(
            f"Validation failed for schema {response_model.__name__}: {val_err}"
        ) from val_err

    except json.JSONDecodeError as json_err:
        raise RuntimeError(
            f"Failed to decode LLM response as JSON for schema {response_model.__name__}: {json_err}"
        ) from json_err

    except OpenAIError as oai_err:
        # Try JSON schema mode fallback if beta parse is unsupported on older API versions
        try:
            fallback_kwargs: Dict[str, Any] = {
                "model": deployment,
                "messages": messages + [
                    {
                        "role": "system",
                        "content": (
                            f"Respond ONLY with valid JSON matching this schema: "
                            f"{json.dumps(response_model.model_json_schema())}"
                        ),
                    }
                ],
                "response_format": {"type": "json_object"},
            }
            if temperature is not None and temperature != 1.0:
                fallback_kwargs["temperature"] = temperature

            try:
                fallback_response = client.chat.completions.create(**fallback_kwargs)
            except OpenAIError as fb_temp_err:
                if "temperature" in str(fb_temp_err).lower() and "temperature" in fallback_kwargs:
                    fallback_kwargs.pop("temperature", None)
                    fallback_response = client.chat.completions.create(**fallback_kwargs)
                else:
                    raise fb_temp_err

            raw = fallback_response.choices[0].message.content
            if not raw:
                raise RuntimeError("LLM returned empty fallback response.")
            data = json.loads(raw)
            return response_model.model_validate(data)
        except Exception as fallback_err:
            raise RuntimeError(
                f"LLM call failed with error: {oai_err}. Fallback also failed: {fallback_err}"
            ) from fallback_err

    except Exception as general_err:
        raise RuntimeError(f"Unexpected error in LLM call: {general_err}") from general_err


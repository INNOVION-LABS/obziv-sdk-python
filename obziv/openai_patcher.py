import functools
from typing import Any
from .auto_instrument import find_caller_frame
from .decorators import observe


def wrap_openai(client: Any) -> Any:
    """
    Wraps an OpenAI client instance to automatically record LLM completions and embeddings.
    """
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        original_create = client.chat.completions.create

        @functools.wraps(original_create)
        def wrapped_chat_create(*args, **kwargs):
            model = kwargs.get("model", "unknown-model")
            file_path, line_no, func_name = find_caller_frame()

            @observe.llm(
                model=model,
                provider="openai",
                name="openai.chat.completions",
                file_path=file_path,
                line_number=line_no,
                function_name=func_name,
            )
            def _call():
                return original_create(*args, **kwargs)

            return _call()

        client.chat.completions.create = wrapped_chat_create

    return client

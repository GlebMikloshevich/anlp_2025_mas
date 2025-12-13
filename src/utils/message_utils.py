from collections.abc import Sequence

from langchain_core.messages import BaseMessage

def get_last_human_message(messages: Sequence[BaseMessage]) -> str | None:
    for message in reversed(messages):
        if hasattr(message, "type") and message.type == "human":
            return message.content
    return None

from collections.abc import Sequence
from typing import (
    Annotated,
    TypedDict,
)

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from const.models import MessageTopicsModel, User

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_profile: User | None
    valid: bool
    error: str | None
    system_message: str | None
    message_topics: MessageTopicsModel | None

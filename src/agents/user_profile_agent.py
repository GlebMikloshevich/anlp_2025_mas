from collections.abc import Sequence
from typing import (
    Annotated,
    TypedDict,
)

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
)
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from langgraph.graph.message import add_messages

from src.agents.base_agent import BaseAgent
from src.const.const import LLM_RETRY
from src.const.models import MessageTopics, User
from src.const.prompts import (
    message_topics_extraction_prompt,
    user_profile_extraction_prompt,
    valid_question_prompt,
)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_profile: User | None
    valid: bool
    error: str | None
    system_message: str | None
    message_topics: MessageTopics | None

class UserProfileAgent(BaseAgent):
    def __init__(self, llm) -> None:
        super().__init__(llm)

        self.user_parser = PydanticOutputParser(pydantic_object=User)
        self.user_prompt_template = PromptTemplate(
            template=user_profile_extraction_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.user_parser.get_format_instructions()},
        )

        self.message_topics_parser = PydanticOutputParser(pydantic_object=MessageTopics)
        self.message_topics_prompt_template = PromptTemplate(
            template=message_topics_extraction_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.message_topics_parser.get_format_instructions()},
        )

    def _compile_graph(self) -> None:
        graph = StateGraph(dict)

        # NOTE: those two call's could be a single llm call but I wrote `validate_topic` before
        # and i had to add some parameter if I should call trainer and/or food agents.
        graph.add_node("validate_topic", self.validate_topic)
        graph.add_node("extract_topics", self.extract_topics)
        graph.add_node("extract_and_validate_user", self.extract_and_validate_data)
        graph.add_node("handle_invalid", self.handle_invalid_input)

        graph.add_edge(START, "validate_topic") # continue or not
        graph.add_edge("extract_topics", "extract_and_validate_user")
        graph.add_edge("extract_and_validate_user", END)
        graph.add_edge("handle_invalid", END)


        graph.add_conditional_edges(
            "validate_topic",
            self.route_after_validation,
            {
                "continue": "extract_topics",
                "invalid_request": "handle_invalid",
            },
        )

        self.graph = graph.compile()

    def validate_topic(self, state: AgentState) -> AgentState:
        message_text = _get_last_human_message(state["messages"])

        prompt = valid_question_prompt.format(
            message=message_text,
        )

        response = self.llm.invoke(prompt).content.strip().lower()
        new_message = AIMessage(content=response)
        if response == "true":
            return {**state, "valid": True}
        else:
            return {
                **state,
                "messages": [new_message],
                "valid": False,
                "system_message": (
                    "Sorry, I'm jsut a training agent and my boss doesn't allow me "
                    "to answer questions other than training and diet =("
                ),
            }

    def extract_topics(self, state: AgentState) -> AgentState:
        message_text = _get_last_human_message(state["messages"])
        message_topic_extraction_chain = self.message_topics_prompt_template | self.llm | self.message_topics_parser
        # TODO(Gleb): check how it works on fail
        for _ in range(LLM_RETRY):
            try:
                parsed_user = message_topic_extraction_chain.invoke({"message": message_text})
                return {
                    **state,
                    "message_topics": MessageTopics.model_validate_json(**parsed_user),
                }
            except:
                message_text += " "  # NOTE: abuse llm caching

            # TODO(Gleb): add AI message
            return {
                **state,
                "message_topics": None,
            }

    def route_after_validation(self, state: AgentState) -> str:
        return "continue" if state.get("valid") else "invalid_request"

    def extract_and_validate_data(self, state: AgentState) -> AgentState:
        message_text = _get_last_human_message(state["messages"])

        user_parser_chain = self.user_prompt_template | self.llm | self.user_parser

        # TODO(Gleb): check how it works on fail
        for _ in range(LLM_RETRY):
            try:
                parsed_user = user_parser_chain.invoke({"message": message_text})
                return {
                    **state,
                    "user_profile": User.model_validate_json(**parsed_user),
                }
            except:
                message_text += " "  # NOTE: abuse llm caching

            # TODO(Gleb): add AI message
            return {
                **state,
                "user_profile": None,
            }

    def handle_invalid_input(self, state: AgentState) -> AgentState:
        return state

def _get_last_human_message(messages: Sequence[BaseMessage]) -> str | None:
    for message in reversed(messages):
        if hasattr(message, "type") and message.type == "human":
            return message["content"]
    return None

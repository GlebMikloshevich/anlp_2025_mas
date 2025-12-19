from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from src.const.agent_states import AgentState
from src.const.const import LLM_RETRY
from src.const.models import MessageTopicsModel, User, ValidTopicModel
from src.const.prompts import (
    message_topics_extraction_prompt,
    user_profile_extraction_prompt,
    valid_question_prompt,
)
from src.utils.message_utils import get_last_human_message

from .base_agent import BaseAgent

class UserProfileAgent(BaseAgent):
    def __init__(self, llm) -> None:
        super().__init__(llm)

        self.user_parser = PydanticOutputParser(pydantic_object=User)
        self.user_prompt_template = PromptTemplate(
            template=user_profile_extraction_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.user_parser.get_format_instructions()},
        )

        self.message_topics_parser = PydanticOutputParser(pydantic_object=MessageTopicsModel)
        self.message_topics_prompt_template = PromptTemplate(
            template=message_topics_extraction_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.message_topics_parser.get_format_instructions()},
        )

        self.valid_topic_parser = PydanticOutputParser(pydantic_object=ValidTopicModel)
        self.valid_question_prompt_template = PromptTemplate(
            template=valid_question_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.valid_topic_parser.get_format_instructions()},
        )

        self._compile_graph()

    def _compile_graph(self) -> None:
        graph = StateGraph(AgentState)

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
        message_text = get_last_human_message(state["messages"])
        valid_question_chain = self.valid_question_prompt_template | self.llm | self.valid_topic_parser

        for _ in range(LLM_RETRY):
            try:
                valid_question = valid_question_chain.invoke({"message": message_text})
                return {
                    **state,
                    "valid": valid_question.valid,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
            "valid": False,
            "system_message": (
                "Sorry, I'm just a training agent and my boss doesn't allow me "
                "to answer questions other than training and diet =("
            ),
        }

    def extract_topics(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])
        message_topic_extraction_chain = self.message_topics_prompt_template | self.llm | self.message_topics_parser
        for _ in range(LLM_RETRY):
            try:
                parsed_topics = message_topic_extraction_chain.invoke({"message": message_text})
                return {
                    **state,
                    "message_topics": parsed_topics,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching

        return {
            **state,
            "message_topics": None,
        }

    def route_after_validation(self, state: AgentState) -> str:
        return "continue" if state.get("valid") else "invalid_request"

    def extract_and_validate_data(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])

        user_parser_chain = self.user_prompt_template | self.llm | self.user_parser

        for _ in range(LLM_RETRY):
            try:
                parsed_user = user_parser_chain.invoke({"message": message_text})
                return {
                    **state,
                    "user_profile": parsed_user,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching

        return {
            **state,
            "user_profile": None,
        }

    def handle_invalid_input(self, state: AgentState) -> AgentState:
        return state

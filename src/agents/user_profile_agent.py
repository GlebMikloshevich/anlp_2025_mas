from typing import (
    Annotated,
    Sequence,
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
from src.const.models import User
from src.const.prompts import (
    user_profile_extraction_prompt,
    valid_question_prompt,
)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_profile: User | None
    valid: bool
    error: str | None


class UserProfileAgent(BaseAgent):
    def __init__(self, llm):
        super().__init__(llm)

        self.user_parser = PydanticOutputParser(pydantic_object=User)
        self.user_prompt_template = PromptTemplate(
            template=user_profile_extraction_prompt,
            input_variables=["message"],
            partial_variables={"format_instructions": self.user_parser.get_format_instructions()}
        )

    def _compile_graph(self) -> None:
        graph = StateGraph(dict)
        graph.add_node("validate_topic", self.validate_topic)
        graph.add_node("extract_and_validate_user", self.extract_and_validate_data)
        graph.add_node("handle_invalid", self.handle_invalid_input)

        graph.add_edge(START, "validate_topic") # continue or not
        # graph.add_edge("validate_topic", "extract_and_validate_user")
        graph.add_edge("extract_and_validate_user", END)
        graph.add_edge("handle_invalid", END)


        graph.add_conditional_edges(
            "validate_topic",
            self.route_after_validation,
            {
                "continue": "extract_and_validate_user",
                "invalid_request": "handle_invalid"
            }
        )

        self.graph = graph.compile()

    def validate_topic(self, state: AgentState) -> AgentState:
        last_message = state["messages"][-1]
        
        prompt = valid_question_prompt.format(
            message=last_message,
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
                "error": "Sorry, I'm jsut a training agent and my boss doesn't allowe me to answer questions other than training and diet =(",
            }

    def route_after_validation(self, state):
        return "continue" if state.get("valid") else "invalid_request"

    def extract_and_validate_data(self, state: AgentState) -> AgentState:
        message_text = ""
        for message in reversed(state["messages"]):
            if hasattr(message, "type") and message.type == "human":
                message_text = message["content"]
                break

        user_parser_chain = self.user_prompt_template | self.llm | self.user_parser

        for _ in range(LLM_RETRY):
            try:
                parsed_user = user_parser_chain.invoke({"message": state})
                return {
                    **state,
                    "user_profile": User.model_validate_json(**parsed_user),
                }
            except:
                message_text += " "  # NOTE: abuse llm caching

            # add AI message
            return {
                **state,
                "user_profile": None,
            }

    def handle_invalid_input(self, state: AgentState) -> AgentState:
        ...
    
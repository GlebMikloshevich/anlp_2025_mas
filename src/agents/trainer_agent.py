import json
import os

from collections.abc import Sequence
from typing import (
    Annotated,
    TypedDict,
)

import requests

from langchain_core.messages import (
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

from const.const import LLM_RETRY
from src.agents.base_agent import BaseAgent
from src.const.const import current_weather_city_url
from src.const.models import (
    TrainigModel,
    TrainingPlanModel,
    User,
    WeatherModel,
)
from src.const.prompts import (
    generate_composed_training,
    generate_goal_prompt,
    generate_training_plan_prompt,
)
from src.utils.message_utils import get_last_human_message

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_profile: User | None
    valid: bool
    error: str | None
    system_message: str | None
    trainings: list[TrainigModel] | None
    weather: WeatherModel | None
    goal: str


class TrainerAgent(BaseAgent):
    def __init__(self, llm) -> None:
        super().__init__(llm)

        self.training_plan_parser = PydanticOutputParser(pydantic_object=TrainingPlanModel)
        self.training_plan_prompt_template = PromptTemplate(
            template=generate_training_plan_prompt,
            input_variables=["goal", "message"],
            partial_variables={"format_instructions": self.training_plan_parser.get_format_instructions()},
        )

        self.training_parser = PydanticOutputParser(pydantic_object=TrainigModel)

        self.gym_training_prompt_template = PromptTemplate(
            template=generate_training_plan_prompt,
            input_variables=["goal", "message", "user_profile", "training_type", "weather"],
            partial_variables={"format_instructions": self.training_parser.get_format_instructions()},
        )

        self.outside_training_prompt_template = PromptTemplate(
            template=generate_training_plan_prompt,
            input_variables=["goal", "message", "user_profile", "training_type", "weather"],
            partial_variables={"format_instructions": self.training_parser.get_format_instructions()},
        )

        self.recovery_training_prompt_template = PromptTemplate(
            template=generate_training_plan_prompt,
            input_variables=["goal", "message", "user_profile", "training_type", "weather"],
            partial_variables={"format_instructions": self.training_parser.get_format_instructions()},
        )

        self._compile_graph()

    def _compile_graph(self) -> None:
        graph = StateGraph(dict)

        # lifecoach generates user goals to use. =)
        graph.add_node("goal_generator", self.generate_goal)

        graph.add_node("get_weather", self.get_weather)

        # plan trainings based on user input and weather
        graph.add_node("training_planner", self.generate_training_plan)

        # NOTE: graph is routed after `training_planner` based on TrainigModel.trainig_type
        graph.add_node("gym_training_generator", self.generate_gym_training)
        graph.add_node("outside_training_generator", self.generate_outside_training)
        graph.add_node("reconvery_training_generator", self.generate_recovery_training)

        graph.add_node("training_composer", self.compose_training)


        graph.add_edge(START, "goal_generator")
        graph.add_edge("goal_generator", "get_weather")
        graph.add_edge("get_weather", "training_planner")

        graph.add_edge("training_generator", "training_composer")
        graph.add_edge("training_generator", "training_composer")
        graph.add_edge("training_generator", "training_composer")

        graph.add_edge("training_composer", END)

        graph.add_conditional_edges(
            "training_planner",
            self.trainer_router,
            {
                "gym": "gym_training_generator",
                "outside": "outside_training_generator",
                "recovery": "reconvery_training_generator",
            },
        )

        self.graph = graph.compile()


    def generate_goal(self, state: AgentState) -> AgentState:
        # TODO(Gleb): save AI message

        user_message = get_last_human_message(state["messages"])
        prompt = generate_goal_prompt.format(message=user_message)
        state["goal"] = self.llm.invole(prompt)
        return state

    # TODO(Gleb): move to `intergrations` folder
    def get_weather(self, state: AgentState) -> AgentState:
        kelvins_to_celsius = -273.15
        if user := state["user_profile"] and state["user_profile"].city:
            querry = current_weather_city_url.format(
                city=user.city,
                api_key=os.environ.get("OPEN_WEATHER_MAP_API_KEY", ""),
            )
            try:
                result = requests.post(url=querry, timeout=20)
                json_result = json.loads(result.text)
                weather_ = json_result.get("weather", [{}])[0]
                main_weather = json_result.get("main", {})
                weather = WeatherModel(
                    temp=main_weather.get("temp", kelvins_to_celsius) - kelvins_to_celsius,
                    temp_min=main_weather.get("temp_min", kelvins_to_celsius) - kelvins_to_celsius,
                    temp_max=main_weather.get("temp_max", kelvins_to_celsius) - kelvins_to_celsius,
                    main=weather_.get("main", ""),
                )
                state["weather"] = weather
            except:
                pass
        return state

    def generate_training_plan(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])
        valid_question_chain = self.training_plan_prompt_template | self.llm | self.training_plan_parser

        for _ in range(LLM_RETRY):
            try:
                training_plan = valid_question_chain.invoke({
                    "message": message_text,
                    "goal": state.get("goal", ""),
                })
                return {
                    **state,
                    "training_plan": training_plan,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
        }

    def compose_training(self, state: AgentState) -> AgentState:
        user_message = get_last_human_message(state["messages"])
        trainigs_text = ""
        if state["trainings"]:
            trainigs_text = "\n".join([str(training_) for training_ in state.get("trainings")])
        prompt = generate_composed_training.format(
            message=user_message,
            goal=state.get("goal", ""),
            trainings=trainigs_text,
        )

        state["training_text"] = self.llm.invole(prompt)
        return state

    def generate_gym_training(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])
        gym_training_chain = self.gym_training_prompt_template | self.llm | self.training_parser

        training_plan = state.get("training_plan", None) # mandatory
        training_plan_description = training_plan.training_plan_description if training_plan else ""

        user_profile = state.get("user_profile", None)
        user_profile_summary = user_profile.training_summary if user_profile else ""
        goal = state.get("goal", "")
        weather = state.get("weather", None)
        weather_summary = str(weather) if weather else ""

        for _ in range(LLM_RETRY):
            try:
                training_text = gym_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "training_text": training_text,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
            "training_error": True,
        }

    def generate_outside_training(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])
        outside_training_chain = self.outside_training_prompt_template | self.llm | self.training_parser

        training_plan = state.get("training_plan", None) # mandatory
        training_plan_description = training_plan.training_plan_description if training_plan else ""

        user_profile = state.get("user_profile", None)
        user_profile_summary = user_profile.training_summary if user_profile else ""
        goal = state.get("goal", "")
        weather = state.get("weather", None)
        weather_summary = str(weather) if weather else ""

        for _ in range(LLM_RETRY):
            try:
                training_text = outside_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "training_text": training_text,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
            "training_error": True,
        }

    def generate_recovery_training(self, state: AgentState) -> AgentState:
        message_text = get_last_human_message(state["messages"])
        recovery_training_chain = self.recovery_training_prompt_template | self.llm | self.training_parser

        training_plan = state.get("training_plan", None) # mandatory
        training_plan_description = training_plan.training_plan_description if training_plan else ""

        user_profile = state.get("user_profile", None)
        user_profile_summary = user_profile.training_summary if user_profile else ""
        goal = state.get("goal", "")
        weather = state.get("weather", None)
        weather_summary = str(weather) if weather else ""

        for _ in range(LLM_RETRY):
            try:
                training_text = recovery_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "training_text": training_text,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
            "training_error": True,
        }

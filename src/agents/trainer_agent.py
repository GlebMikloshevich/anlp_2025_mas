import json
import os

import requests

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from src.agents.base_agent import BaseAgent
from src.const.agent_states import AgentState
from src.const.const import LLM_RETRY, current_weather_city_url
from src.const.models import (
    TrainigModel,
    TrainingPlanModel,
    WeatherModel,
)
from src.const.prompts import (
    generate_composed_training,
    generate_goal_prompt,
    generate_training_plan_prompt,
)
from src.utils.message_utils import get_last_human_message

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
        graph = StateGraph(AgentState)

        # lifecoach generates user goals to use. =)
        graph.add_node("goal_generator", self.generate_goal)

        graph.add_node("get_weather", self.get_weather)

        # plan trainings based on user input and weather
        graph.add_node("training_planner", self.generate_training_plan)

        # NOTE: graph is routed after `training_planner` based on TrainigModel.trainig_type
        graph.add_node("gym_training_generator", self.generate_gym_training)
        graph.add_node("outside_training_generator", self.generate_outside_training)
        graph.add_node("recovery_training_generator", self.generate_recovery_training)

        graph.add_node("training_composer", self.compose_training)


        graph.add_edge(START, "goal_generator")
        graph.add_edge("goal_generator", "get_weather")
        graph.add_edge("get_weather", "training_planner")

        graph.add_edge("gym_training_generator", "training_composer")
        graph.add_edge("outside_training_generator", "training_composer")
        graph.add_edge("recovery_training_generator", "training_composer")

        graph.add_edge("training_composer", END)

        graph.add_conditional_edges(
            "training_planner",
            self.trainer_router,
            {
                "gym": "gym_training_generator",
                "outside": "outside_training_generator",
                "recovery": "recovery_training_generator",
            },
        )

        self.graph = graph.compile()

    def trainer_router(self, state: AgentState) -> str:
        return state["training_plan"].trainig_type

    def generate_goal(self, state: AgentState) -> AgentState:
        # TODO(Gleb): save AI message

        user_message = get_last_human_message(state["messages"])
        prompt = generate_goal_prompt.format(message=user_message)
        state["goal"] = self.llm.invoke(prompt)
        return state

    # TODO(Gleb): move to `intergrations` folder
    def get_weather(self, state: AgentState) -> AgentState:
        kelvins_to_celsius = -273.15
        if state["user_profile"] and state["user_profile"].city:
            querry = current_weather_city_url.format(
                city=state["user_profile"].city.city,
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
        # TODO(Gleb): user mutliple trainings

        if state["trainings"]:
            # trainigs_text = "\n".join([str(training_) for training_ in state.get("trainings")])
            trainigs_text = str(state.get("trainings"))
            prompt = generate_composed_training.format(
                message=user_message,
                goal=state.get("goal", ""),
                trainings=trainigs_text,
            )

            state["training_text"] = self.llm.invoke(prompt)
        else:
            state["error"] = "An error occured =( . Please, try again"
            state["training_error"] = True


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
                trainings = gym_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "trainings": trainings,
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
                trainings = outside_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "trainings": trainings,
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
                trainings = recovery_training_chain.invoke({
                    "message": message_text,
                    "training_plan": training_plan_description,
                    "user": user_profile_summary,
                    "goal": goal,
                    "weather": weather_summary,
                })
                return {
                    **state,
                    "trainings": trainings,
                }
            except:
                message_text += " "  # NOTE: abuse llm caching
        return {
            **state,
            "training_error": True,
        }

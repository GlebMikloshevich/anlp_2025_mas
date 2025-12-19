from collections.abc import Sequence
from typing import (
    Annotated,
    TypedDict,
)

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.const.models import MessageTopicsModel, User, WeatherModel, TrainingPlanModel, TrainigModel, MealModel, DietaryPlanModel, DailyMealModel

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_profile: User | None
    valid: bool
    error: str | None
    system_message: str | None
    message_topics: MessageTopicsModel | None
    weather: WeatherModel | None # ToDo(Gleb): redo, use date
    training_plan: TrainingPlanModel | None
    trainings: TrainigModel | None
    training_text: str | None
    goal: str | None
    training_error: bool | None
    dietary_goal: str | None
    dietary_plan: DietaryPlanModel | None
    daily_meal: DailyMealModel | None
    meals: list[MealModel] | None
    food_text: str | None
    food_error: bool | None
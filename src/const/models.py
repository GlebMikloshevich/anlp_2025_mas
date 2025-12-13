from typing import Literal

from pydantic import BaseModel, Field

class MealModel(BaseModel):
    name: str
    instructions: str
    ingredients: list[str]
    calories: int | None
    proteins: int | None
    carbs: int | None
    fats: int | None

class User(BaseModel):
    training_target: str = Field(description="User's fitness or training goal")
    diliked_activities: list[str] = Field(description="Activities user doesn't enjoy")
    city: str | None = Field(description="City of residence or activity place")
    disliked_food: list[str] = Field(description="Food user dislikes or has allergy to")
    preferred_food: list[str] = Field(description="Food user prefers")
    age: int | None = Field(description="user's aproximate age.", ge=0, le=100)
    gender: Literal["male", "female", "undefined"] = Field(
        description="user's gender",
        default="undefined",
    )

class TrainigModel(BaseModel):
    trainig_type: Literal["gym", "outside", "recovery"] = Field(
        description="training type to route request among trainer agents.",
    )
    warm_up_excercies: list[str] = Field(description="list of warm up training excercices and clarifications.")
    main_excercies: list[str] = Field(description="list of main excercices and clarifications to them.")
    hitch_excercies: list[str] = Field(
        description="list of hitch excercices to slow down after the main excercices and clarifications to them.",
    )
    training_time: int = Field(
        description="total training time in minutes",
        le=300,
    )

class WeatherModel(BaseModel):
    pass

class MessageTopicsModel(BaseModel):
    training: bool = Field("The message contains a question about training activity.")
    food: bool = Field("The message contains information about food.")

class ValidTopicModel(BaseModel):
    valid: bool = Field("Topic is valid or not.")

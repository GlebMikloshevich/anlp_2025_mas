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
    warm_up_exercises: list[str] = Field(description="list of warm up training exercises and clarifications.")
    main_exercises: list[str] = Field(description="list of main exercises and clarifications to them.")
    cool_down_exercises: list[str] = Field(
        description="list of hitch exercises to slow down after the main exercises and clarifications to them.",
    )
    training_time: int = Field(
        description="total training time in minutes",
        le=300,
    )
    def __str__(self) -> str:
        t1 = "\n".join(f"{i+1} {text}" for i, text in enumerate(self.warm_up_exercises))
        t2 = "\n".join(f"{i+1} {text}" for i, text in enumerate(self.main_exercises))
        t3 = "\n".join(f"{i+1} {text}" for i, text in enumerate(self.main_exercises))

        return (
            f"warm up exercises:\n{t1}\n"
            f"main exercises:\n{t2}\n"
            f"cool down exercises:\n{t3}\n\n"
            f"training time: {self.training_time} minutes"
        )

class TrainingPlanModel(BaseModel):
    trainig_type: Literal["gym", "outside", "recovery"] = Field(
        description="training type to route request among trainer agents.",
    )
    training_plan_description: str = Field(
        description="Outline of the exercise plan with clarifications."
    )

class WeatherModel(BaseModel):
    temp_min: float | None
    temp: float | None
    temp_max: float | None
    status: str | None
    main: str | None

class MessageTopicsModel(BaseModel):
    training: bool = Field("The message contains a question about training activity.")
    food: bool = Field("The message contains information about food.")

class ValidTopicModel(BaseModel):
    valid: bool = Field("Topic is valid or not.")

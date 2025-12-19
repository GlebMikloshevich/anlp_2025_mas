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

    @property
    def summary(self) -> str:
        
        ''.join([ingredient for ingredient in self.ingredients])
        return (
            f"{self.name}\n"
            f"calories: {self.calories}\n"
            f"proteins: {self.proteins}\n"
            f"fats: {self.fats}\n"
            f"carbs: {self.carbs}\n\n"
            "ingredients:\n"
            f"{''.join([ingredient for ingredient in self.ingredients])}"
            f"{self.instructions}"
        )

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

    @property
    def training_summary(self) -> str:
        profile_parts = [f"Training target: {self.training_target}"]

        if self.age:
            profile_parts.append(f"Age: {self.age}")

        if self.gender and self.gender != "undefined":
            profile_parts.append(f"Gender: {self.gender}")

        if self.city:
            profile_parts.append(f"Location: {self.city}")

        if self.diliked_activities:
            activities = ", ".join(self.diliked_activities)
            profile_parts.append(f"Avoids: {activities}")

        return "\n".join(profile_parts)

    @property
    def food_summary(self) -> str:
        parts = []

        if self.age is not None:
            parts.append(f"Age: {self.age}")
        if self.gender != "undefined":
            parts.append(f"Gender: {self.gender}")
        if self.city:
            parts.append(f"City: {self.city}")

        parts.append(f"Training Target: {self.training_target}")

        if self.preferred_food:
            parts.append(f"Preferred Food: {', '.join(self.preferred_food)}")

        if self.disliked_food:
            parts.append(f"Disliked Food: {', '.join(self.disliked_food)}")

        return "\n".join(parts)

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
            f"warm up exercises:\n{t1}\n\n"
            f"main exercises:\n{t2}\n\n"
            f"cool down exercises:\n{t3}\n\n"
            f"training time: {self.training_time} minutes"
        )

    @property
    def summary(self) -> str:
        """Returns a concise summary of the training"""
        return (
            f"Training Plan: {len(self.main_exercises)} main exercises, "
            f"{len(self.warm_up_exercises)} warm-ups, "
            f"{len(self.cool_down_exercises)} cool-downs, "
            f"{self.training_time} minutes total"
        )

class TrainingPlanModel(BaseModel):
    trainig_type: Literal["gym", "outside", "recovery"] = Field(
        description=(
            "training type to route request among trainer agents.\n"
            "`gym` - any training in the gym or inside a building. e.g. a swimming pool.\n"
            "`outside` - training outside\n"
            "`recovery` - recovery training after injury, illness or championship."
        ),
    )
    training_plan_description: str = Field(
        description="Outline of the exercise plan with clarifications.",
    )

class WeatherModel(BaseModel):
    temp_min: float | None
    temp: float | None
    temp_max: float | None
    status: str | None
    main: str | None

    def __str__(self) -> str:
        if not self.temp:
            return "Weather data is not available"

        temp_info = []
        if self.temp:
            temp_info.append(f"current temperature: {self.temp:.1f}°C")
        if self.temp_min and self.temp_max:
            temp_info.append(f"temperature interval: from {self.temp_min:.1f}°C to {self.temp_max:.1f}°C")

        conditions = []
        if self.status:
            conditions.append(self.status)
        if self.main:
            conditions.append(self.main)

        temp_str = " ".join(temp_info)
        cond_str = ", ".join(conditions) if conditions else ""

        return f"{temp_str}{' - ' if cond_str else ''}{cond_str}"

class MessageTopicsModel(BaseModel):
    training: bool = Field(description="The message contains a question about training activity.")
    food: bool = Field(description="The message contains information about food.")

class ValidTopicModel(BaseModel):
    valid: bool = Field(description="Topic is valid or not.")

class DietaryPlanModel(BaseModel):
    plan_type: Literal["weight_loss", "muscle_gain", "maintenance", "vegan", "keto", "mediterranean"]
    plan_description: str
    daily_calories: int
    dietary_restrictions: list[str] = []

    @property
    def plan_summary(self) -> str:
        return (
            f"plan type: {self.plan_type}"
            f"plan description: {self.plan_description}"
            f"daily calories: {self.daily_calories}"
            f"dietary restrictions: {', '.join(self.dietary_restrictions)}"
        )

class DailyMealModel(BaseModel):
    breakfast: list[MealModel] | None
    lunch: list[MealModel] | None
    dinner: list[MealModel] | None
    snack: list[MealModel] | None

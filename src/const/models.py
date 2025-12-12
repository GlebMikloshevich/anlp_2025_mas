from pydantic import BaseModel, Field

class Meal(BaseModel):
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

class ActivateModels(BaseModel):
    training: bool
    food: bool
    
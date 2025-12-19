import logging

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import END, START, StateGraph

from src.agents.base_agent import BaseAgent
from src.const.agent_states import AgentState
from src.const.const import LLM_RETRY
from src.const.models import DailyMealModel, DietaryPlanModel
from src.utils.message_utils import get_last_human_message

class NutritionistAgent(BaseAgent):
    def __init__(self, llm) -> None:
        super().__init__(llm)

        # Parser and prompt for dietary plan
        self.dietary_plan_parser = PydanticOutputParser(pydantic_object=DietaryPlanModel)
        self.dietary_plan_prompt_template = PromptTemplate(
            template="""Generate a dietary plan based on user's goals and profile.

            User Profile: {user_profile}
            User Message: {message}

            {format_instructions}

            Generate a personalized dietary plan:""",
            input_variables=["message", "user_profile", "dietary_goal"],
            partial_variables={"format_instructions": self.dietary_plan_parser.get_format_instructions()},
        )

        # Parser for DailyMealModel
        self.daily_meal_parser = PydanticOutputParser(pydantic_object=DailyMealModel)

        # Prompt for generating full daily meal plan
        self.daily_meal_prompt_template = PromptTemplate(
            template="""Generate a complete daily meal plan based on the dietary plan and user preferences.

            Dietary Plan: {dietary_plan}
            User Profile: {user_profile}

            Instructions:
            1. Generate at least 1-2 breakfast options
            2. Generate at least 1-2 lunch options
            3. Generate at least 1-2 dinner options
            4. Generate 1-2 snack options if appropriate
            5. Ensure all meals align with the dietary plan

            {format_instructions}

            Generate a complete daily meal plan:""",
            input_variables=["dietary_plan", "user_profile"],
            partial_variables={"format_instructions": self.daily_meal_parser.get_format_instructions()},
        )

        self._compile_graph()

    def _compile_graph(self) -> None:
        graph = StateGraph(AgentState)

        graph.add_node("dietary_planner", self.generate_dietary_plan)
        graph.add_node("daily_meal_generator", self.generate_daily_meals)
        graph.add_node("meal_composer", self.compose_meal_plan)

        graph.add_edge(START, "dietary_planner")
        graph.add_edge("dietary_planner", "daily_meal_generator")
        graph.add_edge("daily_meal_generator", "meal_composer")
        graph.add_edge("meal_composer", END)

        self.graph = graph.compile()

    def generate_dietary_plan(self, state: AgentState) -> AgentState:
        """Generate a comprehensive dietary plan"""
        message_text = get_last_human_message(state["messages"]) or " "
        dietary_plan_chain = self.dietary_plan_prompt_template | self.llm | self.dietary_plan_parser

        user_profile = state.get("user_profile", None)
        user_profile_summary = user_profile.food_summary if user_profile else ""

        for _ in range(LLM_RETRY):
            try:
                dietary_plan = dietary_plan_chain.invoke({
                    "message": message_text,
                    "user_profile": user_profile_summary,
                })
                state["dietary_plan"] = dietary_plan
                return state
            except:
                message_text += " "

        state["food_error"] = True
        return state


    def generate_daily_meals(self, state: AgentState) -> AgentState:
        """Generate complete daily meal plan in one go"""
        message_text = get_last_human_message(state["messages"]) or " "
        daily_meal_chain = self.daily_meal_prompt_template | self.llm | self.daily_meal_parser

        dietary_plan = state.get("dietary_plan", None)
        dietary_plan_description = dietary_plan.plan_summary if dietary_plan else ""

        user_profile = state.get("user_profile", None)
        user_profile_summary = user_profile.food_summary if user_profile else ""

        for _ in range(LLM_RETRY):
            try:
                daily_meals = daily_meal_chain.invoke({
                    "dietary_plan": dietary_plan_description,
                    "user_profile": user_profile_summary,
                })

                state["daily_meal"] = daily_meals
                return state

            except Exception as e:
                logging.error(f"Error generating daily meals: {e}")
                message_text += " "

        state["food_error"] = True
        return state

    def compose_meal_plan(self, state: AgentState) -> AgentState:
        """Compose final meal plan text with nutrition summary"""
        user_message = get_last_human_message(state["messages"]) or " "

        if "daily_meal" not in state:
            state["food_error"] = True
            return state
        daily_meal = state["daily_meal"]

        # Build structured meal plan text
        texts = []
        for meal_type in ["breakfast", "lunch", "dinner", "snack"]:
            food_list = getattr(daily_meal, meal_type)
            meal_text = (
                f"{meal_type}"
                f"{''.join(meal_item.summary for meal_item in food_list)}"
            )
            texts.append(meal_text)

        plan_summary = state.get("dietary_plan").plan_summary
        prompt = f"""Compose a comprehensive and friendly daily meal plan based on the generated options.

        User Request: {user_message}
        Generate meal plan:

        {plan_summary}
        Generated Meals:
        {'\n\n'.join(texts)}


        Write an engaging meal plan summary that:
        1. Introduces the meal plan concept
        2. Explains how to mix and match options
        3. Provides preparation tips
        4. Offers serving suggestions
        5. Includes storage and meal prep advice
        6. Encourages the user with motivational tips

        Make it practical, actionable, and supportive:"""

        state["food_text"] = self.llm.invoke(prompt)

        return state

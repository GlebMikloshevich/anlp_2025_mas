from aiohttp.web import route
import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_community.callbacks import get_openai_callback

from src.agents.user_profile_agent import UserProfileAgent
from src.agents.trainer_agent import TrainerAgent
from src.agents.cooker_agent import NutritionistAgent
from src.const.agent_states import AgentState
from src.const.prompts import final_result_prompt
from src.utils.message_utils import get_last_human_message
from src.const.text import error_placeholder


class MAS:
    def __init__(self, base_url: str, OPENAI_API_KEY: str, model_name: str):
        llm_model = ChatOpenAI(base_url=base_url, api_key=OPENAI_API_KEY, model=model_name, temperature=0.7)

        self.user_profile_agent = UserProfileAgent(llm=llm_model)
        self.trainer_agent = TrainerAgent(llm=llm_model)
        self.nutritionist_agent = NutritionistAgent(llm=llm_model)
        self.llm = llm_model

    def __call__(self, query: str) -> str:
        state = AgentState(
            messages=[
                HumanMessage(
                    content=query,
                )
            ]
        )
    
        routed_state = self.user_profile_agent.graph.invoke(state)
        if not routed_state["valid"]:
            return routed_state.get("system_message", error_placeholder)
        
        train_state = None
        if routed_state["message_topics"].training:
            train_state = self.trainer_agent.graph.invoke(routed_state)

        food_state = None
        if routed_state["message_topics"].food:
            food_state_input = train_state if train_state is not None else routed_state
            food_state = self.nutritionist_agent.graph.invoke(food_state_input)
        if food_state and train_state:
            user_message = get_last_human_message(food_state["messages"]) or " "
            training_text = train_state["training_text"]
            food_text = food_state["food_text"]
            final_result_prompt.format(
                user_message=user_message,
                training_text=training_text,
                food_text=food_text
            )

            text = self.llm.invoke(final_result_prompt)
            return text.content
        elif food_state:
            return food_state["food_text"].content
        elif train_state:
            return train_state["training_text"].content
        else:
            return routed_state.get("error", error_placeholder)

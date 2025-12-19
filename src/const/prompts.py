valid_question_prompt = (
    "Is this question about fitness training or food/recipes?\n"
    'Return ONLY "yes" or "no".\n'

    "Question: {message}\n"

    "Examples:\n"
    '- "I want to lose weight" - true\n'
    '- "Best chicken recipe" - true\n'
    '- "I want to build muscles" - true\n'
    "- \"What's the weather?\" - false\n"
    '- "Tell me a joke" - false\n\n'

    "{format_instructions}\n"
    "Return only json."
)

user_profile_extraction_prompt = (
    "Extract user profile data from this message.\n"
    "Use None for missing fields.\n"

    "Message: {message}\n\n"

    "{format_instructions}.\n"
    "Return only json."
)

message_topics_extraction_prompt = (
    "Analyze the message and answer on questions:.\n"
    "message contains information about training, message contains information about diet"
    "Use False for missing fields.\n"

    "Message: {message}\n\n"

    "{format_instructions}.\n"
    "Return only json."
)

generate_goal_prompt = (
    "You're a lifecoach. Based on used request. You generate goal that alligs with his goal. For example:\n"
    "1) I have a back pain -> muscle strengthening\n"
    "2) I fell from bike and my wrist hurt -> injury recovery and muscle strengtening\n"
    "3) I wan't to get in shape till summer -> get in shape\n\n"

    "The goal can be more complex.\n"
    "user message: {message}"
)

generate_training_plan_prompt = (
    "Analyze the user's message and return the training plan.\n"
    "message contains user's request about training with, "
    "try create a detailed outline of the training plan "
    "for the user that fits user's message and training goal the bet.\n"
    "Training goal: {goal}\n"

    "Message: {message}\n\n"

    "{format_instructions}.\n"
    "Return only json."
)

generate_composed_training = (
    "Based on the following context, compose a cohesive and engaging training text:\n\n"
    
    "GOAL: {goal}\n"
    "USER'S MESSAGE: {message}\n"
    "EXISTING CONTENT: {trainings}\n\n"
    
    "Create a well-structured, pleasant-to-read training text that addresses the user's needs "
    "while achieving the stated goal. Incorporate relevant information from existing content "
    "as appropriate. Output only the final composed training text without any additional commentary."
)

gym_training_prompt = (
    "As an expert personal trainer, create a detailed gym workout plan based on the following information:\n\n"
    
    "USER'S FITNESS GOAL: {goal}\n"
    "USER'S SPECIFIC REQUEST: {message}\n"
    "USER PROFILE: {user_profile}\n"
    "TRAINING PLAN TYPE: {training_type}\n"
    "WEATHER CONDITIONS: {weather}\n\n"
    
    "Generate a comprehensive, safe, and effective gym training session that addresses the user's goals "
    "while considering their profile and any constraints. Structure the workout with clear sections "
    "for warm-up, main exercises, and cool-down. Include specific exercises, sets, reps, rest periods, "
    "and important form cues. Tailor the intensity and volume to be appropriate for the user's level.\n\n"
    "Output only the final training text without any additional commentary.\n\n"

    "{format_instructions}.\n"
    "Return only json."
)


outside_training_prompt = (
    "As an expert outdoor fitness coach, create a detailed outdoor workout plan based on the following information:\n\n"
    
    "USER'S FITNESS GOAL: {goal}\n"
    "USER'S SPECIFIC REQUEST: {message}\n"
    "USER PROFILE: {user_profile}\n"
    "TRAINING PLAN TYPE: {training_type}\n"
    "WEATHER CONDITIONS: {weather}\n\n"
    
    "Generate a comprehensive, safe, and effective outdoor training session that leverages natural environments "
    "and available outdoor spaces. Consider weather conditions, terrain, and seasonal factors. "
    "Structure the workout with clear sections for warm-up, main exercises, and cool-down. "
    "Include bodyweight exercises, running/cycling routes, park equipment usage, or natural terrain challenges. "
    "Provide specific exercises, durations, distances, intensity levels, and safety considerations. "
    "Tailor the workout to be appropriate for outdoor conditions and the user's fitness level.\n\n"
    
    "OUTDOOR-SPECIFIC CONSIDERATIONS:\n"
    "- Weather-appropriate clothing recommendations\n"
    "- Terrain safety and navigation tips\n"
    "- Hydration and sun protection needs\n"
    "- Alternative indoor options if weather is extreme\n"
    "- Public space etiquette and safety\n\n"
    
    "Output only the final outdoor training text without any additional commentary.\n\n"

    "{format_instructions}.\n"
    "Return only json."
)

recovery_training_prompt = (
    "As a certified rehabilitation specialist and recovery coach, create a gentle recovery workout plan based on the following information:\n\n"
    
    "USER'S FITNESS GOAL: {goal}\n"
    "USER'S SPECIFIC REQUEST: {message}\n"
    "USER PROFILE: {user_profile}\n"
    "TRAINING PLAN TYPE: {training_type}\n"
    "WEATHER CONDITIONS: {weather}\n\n"
    
    "Generate a safe, gentle, and therapeutic recovery session designed for post-injury, post-illness, "
    "post-competition recovery, or general active recovery days. Prioritize safety, pain-free movement, "
    "and gradual progression over intensity. The focus should be on mobility, circulation, "
    "and gentle movement rather than strength or endurance gains.\n\n"
    
    "Structure the session with:\n"
    "1. Gentle warm-up and mobility work\n"
    "2. Low-impact recovery exercises\n"
    "3. Stretching and relaxation techniques\n"
    "4. Breathing and mindfulness components\n\n"
    
    "RECOVERY-SPECIFIC GUIDELINES:\n"
    "- NO high-impact or strenuous exercises\n"
    "- Emphasize pain-free range of motion only\n"
    "- Include rest periods and hydration reminders\n"
    "- Suggest modifications for any discomfort\n"
    "- Focus on mind-body connection and gentle movement\n"
    "- Recommend when to stop and seek professional help\n\n"
    
    "Output only the final recovery training text without any additional commentary.\n\n"

    "{format_instructions}.\n"
    "Return only json."
)


final_result_prompt = (
    "Compose a comprehensive and friendly trainig and daily meal plan.\n\n"

    "User Request: {user_message}\n\n"
    "Training plan: {training_text}\n\n"
    "Food plan: {food_text}\n\n"
    "Write an engaging text.\n"
    "Make it practical, actionable, and supportive:"
)
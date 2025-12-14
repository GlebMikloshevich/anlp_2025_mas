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

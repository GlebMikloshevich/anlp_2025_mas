valid_question_prompt = (
    "Is this question about fitness training or food/recipes?\n"
    'Return ONLY "yes" or "no".\n'

    "Question: {message}\n"

    "Examples:\n"
    '- "I want to lose weight" - true\n'
    '- "Best chicken recipe" - true\n'
    "- \"What's the weather?\" - false\n"
    '- "Tell me a joke" - false\n\n\n'
    "return only true of false"
)

user_profile_extraction_prompt = (
    "Extract user profile data from this message.\n"
    "Use null for missing fields.\n"

    "Message: {message}\n\n"

    "{format_instructions}.\n"
    "Return only json."
)


message_topics_extraction_prompt = (
    "Analyze the message and answer on questions:.\n"
    "message contains information about training, message contains information about diet"
    "Use null for missing fields.\n"

    "Message: {message}\n\n"

    "{format_instructions}.\n"
    "Return only json."
)

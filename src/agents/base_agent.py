class BaseAgent:
    def __init__(
        self,
        llm,
        tools = None,
    ) -> None:
        self.llm = llm

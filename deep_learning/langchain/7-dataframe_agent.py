#!/usr/bin/env python3
"""Agent to ask questions about a DataFrame."""
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent  # noqa: E501


def create_dataframe_agent(llm, df):
    """Create the pandas agent for df."""
    # careful, this runs the python code the model writes
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,
        # parsing errors goes here or it gets ignored
        agent_executor_kwargs={"handle_parsing_errors": True}
    )
    return agent

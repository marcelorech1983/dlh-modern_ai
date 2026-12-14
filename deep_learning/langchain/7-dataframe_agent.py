#!/usr/bin/env python3
"""Agent to ask questions about a DataFrame."""
import langchain_experimental.agents


def create_dataframe_agent(llm, df):
    """Create the pandas agent for df."""
    # careful, this runs the python code the model writes
    agent = langchain_experimental.agents.create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,
        # parsing errors goes here or it gets ignored
        agent_executor_kwargs={"handle_parsing_errors": True}
    )
    return agent

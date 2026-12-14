#!/usr/bin/env python3
"""Build an agent that answers questions about a pandas DataFrame."""
import langchain_experimental.agents


def create_dataframe_agent(llm, df):
    """Return a pandas DataFrame agent for df."""
    # careful: the agent runs Python code written by the model
    agent = langchain_experimental.agents.create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,
        # this setting belongs to the executor inside the agent
        agent_executor_kwargs={"handle_parsing_errors": True}
    )
    return agent

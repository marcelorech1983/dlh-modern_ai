#!/usr/bin/env python3
"""Agent that can use tools like wikipedia."""
from langchain import agents
from langchain_community.agent_toolkits import load_tools


def load_agent_with_toolkit(llm, toolkit_names, prompt):
    """Load the tools and wrap the agent in an executor."""
    # some tools need the llm too, so I pass it
    tools = load_tools.load_tools(
        toolkit_names, llm=llm
    )

    # agent only picks the tool
    agent = agents.create_tool_calling_agent(llm, tools, prompt)

    # executor is what really runs it, verbose to see the steps
    executor = agents.AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )
    return executor

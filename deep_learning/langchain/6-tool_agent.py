#!/usr/bin/env python3
"""Build an agent that can choose and use tools."""
import langchain.agents
import langchain_community.agent_toolkits.load_tools


def load_agent_with_toolkit(llm, toolkit_names, prompt):
    """Return an AgentExecutor that can use the tools in toolkit_names."""
    # turn the tool names into real tools (some tools need the llm)
    tools = langchain_community.agent_toolkits.load_tools.load_tools(
        toolkit_names, llm=llm
    )

    # the agent decides which tool to call
    agent = langchain.agents.create_tool_calling_agent(llm, tools, prompt)

    # the executor runs the tools and shows each step
    executor = langchain.agents.AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True
    )
    return executor

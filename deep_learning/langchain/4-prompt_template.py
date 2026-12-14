#!/usr/bin/env python3
"""Prompt template with variables."""
import langchain_core.prompts


def create_prompt_template(template_str, input_variables):
    """Create the template, we fill it later with format."""
    # the variables are the names between { }
    template = langchain_core.prompts.PromptTemplate(
        template=template_str,
        input_variables=input_variables
    )
    return template

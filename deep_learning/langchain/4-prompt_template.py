#!/usr/bin/env python3
"""Make a reusable prompt with placeholders."""
import langchain_core.prompts


def create_prompt_template(template_str, input_variables):
    """Return a PromptTemplate that we can fill with different values."""
    # names inside {} in template_str are the placeholders
    template = langchain_core.prompts.PromptTemplate(
        template=template_str,
        input_variables=input_variables
    )
    return template

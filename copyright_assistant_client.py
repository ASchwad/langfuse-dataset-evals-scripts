"""
Copyright Assistant Client

Mock copyright assistant that uses OpenAI directly for testing and demos.
"""

import os
from openai import OpenAI


def call_copyright_assistant_api(query: str) -> str:
    """
    Call the copyright assistant (mock mode).

    Args:
        query: The user's copyright question

    Returns:
        The assistant's response
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    system_prompt = """You are a helpful copyright law assistant.
Provide accurate, concise information about copyright law.
Focus on U.S. copyright law unless otherwise specified.
Keep responses clear and informative."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.7
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Error calling assistant: {str(e)}"

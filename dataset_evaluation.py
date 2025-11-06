"""
Langfuse LLM-as-a-Judge Evaluation Script

This script reads a ground truth dataset and creates an experiment run based on it.
The judge evaluator is automatically applied and doesn't need to be invoked specifically.
It is however currently imperative to update the trace input and output.
Additional, custom metrics (here: exact_match_eval) can be defined and need to be invoked.
"""

import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


# Exemplary application
def request_to_copyright_assistant(content: str):
    """
    Makes a request to the copyright assistant (mock mode).

    Args:
        content: The user query/content to send to the assistant

    Returns:
        The generation response from the assistant
    """
    from copyright_assistant_client import call_copyright_assistant_api
    return call_copyright_assistant_api(content)


# Custom evaluation metric
def exact_match_eval(output, expected_output):
    """
    Simple exact match evaluation metric.

    Args:
        output: The actual output from the LLM
        expected_output: The expected output from ground truth

    Returns:
        Boolean indicating if outputs match exactly
    """
    return output == expected_output


# Initialize client and read ground truth dataset
langfuse_client = get_client()
dataset = langfuse_client.get_dataset("default_eval_dataset_copyright")

# Loop over the dataset items
for item in dataset.items:
    # Use the item.run() context manager for automatic trace linking
    with item.run(
        run_name=f"test_tracing_{timestamp}",
        run_description="Quick LLM evaluation test based on wiki article",
    ) as trace_id:
        # Execute your LLM-app against the dataset item input
        output = request_to_copyright_assistant(item.input.get('query'))
        # Input/ Output specification IMPERATIVE
        langfuse_client.update_current_trace(input=item.input, output=output)

        # Add custom evaluation results to experiment trace
        trace_id.score(
            name="exact_match_eval",
            value=exact_match_eval(output, item.expected_output)
        )

# Flush the langfuse client to ensure all data is sent to the server at the end of the experiment run
langfuse_client.flush()

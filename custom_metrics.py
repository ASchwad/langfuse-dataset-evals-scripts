"""
Custom Evaluation Metrics for Langfuse

This module demonstrates how to create custom evaluation metrics
and attach them to a dataset run in Langfuse.
"""

from datetime import datetime
from langfuse import get_client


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


def example_usage_with_custom_metrics():
    """
    Example showing how to use custom metrics in a dataset evaluation run.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
            # output = your_llm_function(item.input.get('query'))
            output = "placeholder_output"  # Replace with actual LLM call

            # Input/ Output specification IMPERATIVE
            langfuse_client.update_current_trace(input=item.input, output=output)

            # Add custom evaluation results to experiment trace
            trace_id.score(
                name="exact_match_eval",
                value=exact_match_eval(output, item.expected_output)
            )

    # Flush the langfuse client to ensure all data is sent to the server
    langfuse_client.flush()


if __name__ == "__main__":
    example_usage_with_custom_metrics()

"""
Run Langfuse Experiment with LLM-as-a-Judge Evaluators

This script demonstrates the complete workflow:
1. Load dataset from Langfuse
2. Define task function to call assistant
3. Define evaluators (LLM-as-a-Judge)
4. Run experiment
5. Export results
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langfuse import get_client, Evaluation

from copyright_assistant_client import call_copyright_assistant_api
from llm_evaluators import (
    similarity_evaluator,
    conciseness_evaluator,
    citation_quality_evaluator,
    completeness_evaluator
)
from custom_metrics import exact_match_eval

load_dotenv()


def task_function(*, item, **kwargs):
    """
    Task function that calls the copyright assistant.

    This is where your custom assistant API call happens.
    Langfuse will automatically trace the input/output.

    Args:
        item: Dataset item containing input/expected_output
        **kwargs: Additional arguments from Langfuse

    Returns:
        The assistant's response
    """
    # Access item attributes (not dictionary keys)
    query = item.input.get("query") if hasattr(item, 'input') else item.get("input", {}).get("query")

    # Call your assistant (mock mode)
    response = call_copyright_assistant_api(query)

    return response


def exact_match_evaluator_wrapper(*, output, expected_output, **kwargs):
    """
    Wrapper for exact match evaluator to return Evaluation object.

    Args:
        output: The assistant's response
        expected_output: Ground truth answer
        **kwargs: Additional arguments

    Returns:
        Evaluation object
    """
    is_match = exact_match_eval(output, expected_output)

    return Evaluation(
        name="exact_match",
        value=1.0 if is_match else 0.0,
        comment="Exact match" if is_match else "No exact match"
    )


def compute_average_scores(*, item_results, **kwargs):
    """
    Run-level evaluator to compute aggregate metrics.

    Args:
        item_results: List of results from all dataset items
        **kwargs: Additional arguments

    Returns:
        Evaluation object with average scores
    """
    # Collect all scores by name
    scores_by_name = {}

    for result in item_results:
        for eval_result in result.evaluations:
            if eval_result.name not in scores_by_name:
                scores_by_name[eval_result.name] = []
            scores_by_name[eval_result.name].append(eval_result.value)

    # Compute averages
    averages = {}
    for name, scores in scores_by_name.items():
        avg = sum(scores) / len(scores) if scores else 0
        averages[name] = avg

    # Format as a comment
    comment = "Average Scores:\n"
    for name, avg in averages.items():
        comment += f"  - {name}: {avg:.3f}\n"

    # Return the overall average as the value
    overall_avg = sum(averages.values()) / len(averages) if averages else 0

    return Evaluation(
        name="overall_average_score",
        value=overall_avg,
        comment=comment
    )


def export_results_to_json(result, filename: str = None):
    """
    Export experiment results to JSON file.

    Args:
        result: The experiment result object
        filename: Optional filename, auto-generated if not provided
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"experiment_results_{timestamp}.json"

    export_data = {
        "experiment_name": result.name if hasattr(result, 'name') else "experiment",
        "timestamp": datetime.now().isoformat(),
        "run_evaluations": [
            {
                "name": eval.name,
                "value": eval.value,
                "comment": eval.comment
            }
            for eval in (result.run_evaluations if hasattr(result, 'run_evaluations') else [])
        ],
        "item_count": len(result.item_results) if hasattr(result, 'item_results') else 0,
        "metadata": result.metadata if hasattr(result, 'metadata') else {}
    }

    # Add item-level results
    if hasattr(result, 'item_results'):
        export_data["items"] = []
        for item in result.item_results:
            item_data = {
                "evaluations": [
                    {
                        "name": eval.name,
                        "value": eval.value,
                        "comment": eval.comment
                    }
                    for eval in item.evaluations
                ]
            }
            export_data["items"].append(item_data)

    with open(filename, 'w') as f:
        json.dump(export_data, f, indent=2)

    print(f"\n✓ Results exported to: {filename}")


def main():
    """
    Main function to run the experiment.
    """
    print("=" * 70)
    print("LANGFUSE EXPERIMENT RUNNER - Copyright Assistant Evaluation")
    print("=" * 70)

    # Initialize Langfuse client
    print("\n1. Initializing Langfuse client...")
    langfuse = get_client()

    # Get dataset
    print("2. Loading dataset from Langfuse...")
    dataset_name = "default_eval_dataset_copyright"
    dataset = langfuse.get_dataset(dataset_name)
    print(f"   ✓ Loaded dataset: {dataset_name}")

    # Define evaluators to use
    evaluators = [
        similarity_evaluator,           # Primary: How similar to expected answer
        completeness_evaluator,         # Are all aspects covered
        conciseness_evaluator,          # Is it appropriately brief
        citation_quality_evaluator,     # Are citations/references included
        exact_match_evaluator_wrapper   # Simple exact match check
    ]

    print(f"3. Configured {len(evaluators)} evaluators:")
    for evaluator in evaluators:
        print(f"   - {evaluator.__name__}")

    # Run experiment
    print("\n4. Running experiment...")
    print("   (This will call the assistant for each query and evaluate responses)")

    try:
        result = dataset.run_experiment(
            name=f"Copyright Assistant Eval {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            description="Comprehensive evaluation with LLM-as-a-Judge",
            task=task_function,
            evaluators=evaluators,
            run_evaluators=[compute_average_scores],
            max_concurrency=3,  # Run 3 evaluations in parallel
            metadata={
                "model": "gpt-4o-mini (mock)",
                "evaluator_model": "gpt-4o-mini",
                "timestamp": datetime.now().isoformat()
            }
        )

        print("\n" + "=" * 70)
        print("EXPERIMENT COMPLETE!")
        print("=" * 70)

        # Display results
        if hasattr(result, 'format'):
            print("\n" + result.format())

        # Export to JSON
        print("\n5. Exporting results...")
        export_results_to_json(result)

        print("\n" + "=" * 70)
        print("✓ All done! View detailed results in Langfuse dashboard:")
        print(f"  {os.getenv('LANGFUSE_HOST', 'https://cloud.langfuse.com')}")
        print("=" * 70)

    except Exception as e:
        print(f"\n✗ Error running experiment: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

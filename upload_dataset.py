"""
Upload Dataset to Langfuse

This script uploads a dataset from a JSON file to Langfuse via the Python SDK.
The dataset can then be used for LLM-as-a-judge evaluations.
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv
from langfuse import Langfuse

load_dotenv()


def load_dataset_from_json(file_path: str) -> list:
    """
    Load dataset from a JSON file.

    Args:
        file_path: Path to the JSON file containing dataset items

    Returns:
        List of dataset items
    """
    with open(file_path, 'r') as f:
        return json.load(f)


def create_or_get_dataset(client: Langfuse, dataset_name: str, description: str = None):
    """
    Create a new dataset or get existing one.

    Args:
        client: Langfuse client instance
        dataset_name: Name of the dataset
        description: Optional description of the dataset

    Returns:
        Dataset object
    """
    try:
        # Try to get existing dataset
        dataset = client.get_dataset(dataset_name)
        print(f"Found existing dataset: {dataset_name}")
        return dataset
    except Exception as e:
        # Create new dataset if it doesn't exist
        print(f"Creating new dataset: {dataset_name}")
        dataset = client.create_dataset(
            name=dataset_name,
            description=description or f"Ground truth dataset for evaluation"
        )
        return dataset


def upload_dataset_items(client: Langfuse, dataset_name: str, items: list):
    """
    Upload dataset items to Langfuse.

    Args:
        client: Langfuse client instance
        dataset_name: Name of the dataset to upload to
        items: List of dataset items containing input, expected_output, and metadata
    """
    print(f"\nUploading {len(items)} items to dataset '{dataset_name}'...")

    for idx, item in enumerate(items, 1):
        try:
            client.create_dataset_item(
                dataset_name=dataset_name,
                input=item.get('input'),
                expected_output=item.get('expected_output'),
                metadata=item.get('metadata', {})
            )
            print(f"  ✓ Uploaded item {idx}/{len(items)}: {item['input'].get('query', '')[:60]}...")
        except Exception as e:
            print(f"  ✗ Failed to upload item {idx}: {str(e)}")

    print(f"\n✓ Dataset upload complete!")


def main():
    """
    Main function to orchestrate dataset upload.
    """
    # Configuration
    DATASET_NAME = "default_eval_dataset_copyright"
    DATASET_DESCRIPTION = "Ground truth dataset for copyright assistant evaluation"
    DATASET_FILE = "sample_dataset.json"

    # Initialize Langfuse client
    print("Initializing Langfuse client...")
    langfuse_client = Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    )

    # Load dataset from JSON file
    print(f"Loading dataset from {DATASET_FILE}...")
    dataset_items = load_dataset_from_json(DATASET_FILE)
    print(f"Loaded {len(dataset_items)} items from JSON file")

    # Create or get dataset
    dataset = create_or_get_dataset(
        langfuse_client,
        DATASET_NAME,
        DATASET_DESCRIPTION
    )

    # Upload items
    upload_dataset_items(langfuse_client, DATASET_NAME, dataset_items)

    # Flush to ensure all data is sent
    print("\nFlushing client to ensure all data is sent...")
    langfuse_client.flush()

    print(f"\n✓ All done! Dataset '{DATASET_NAME}' is ready for evaluation.")
    print(f"  View it at: {os.getenv('LANGFUSE_HOST', 'https://cloud.langfuse.com')}")


if __name__ == "__main__":
    main()

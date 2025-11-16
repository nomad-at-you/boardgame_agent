"""
Synthetic test data generation for Gloomhaven agent evaluation.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any

from llama_index.llms.ollama import Ollama


def generate_synthetic_examples(
    seed_examples: List[Dict[str, Any]],
    num_examples: int = 15,
    model: str = "qwen3:4b",
    timeout: float = 600.0
) -> List[Dict[str, Any]]:
    """
    Generate synthetic test examples using Ollama LLM.

    Args:
        seed_examples: List of seed examples to base generation on
        num_examples: Number of synthetic examples to generate
        model: Ollama model to use
        timeout: Request timeout in seconds

    Returns:
        List of synthetic test examples with same format as seed examples
    """
    from ollama import Client
    import time

    # Initialize Ollama client for streaming
    client = Client()

    # Create prompt
    prompt = f"""You are generating test scenarios for a Gloomhaven rule validation agent.

Based on these seed examples, generate {num_examples} NEW Gloomhaven rule validation scenarios:

SEED EXAMPLES:
{json.dumps(seed_examples, indent=2)}

Generate {num_examples} diverse scenarios covering different Gloomhaven rules (combat, movement, exhaustion, conditions, elements, looting, setup, etc.).
Each scenario should test a specific rule and include both correct and incorrect applications.

Return ONLY a valid JSON array with this exact format:
[
  {{
    "question": "Specific scenario question ending with 'Was this correct?' or similar",
    "expected_is_correct": true or false,
    "expected_category": "Character" or "Combat" or "Scenario" or "BoardGameSetup",
    "description": "Brief description of what this tests"
  }}
]

Return ONLY the JSON array, no other text."""

    print(f"🔄 Generating {num_examples} synthetic examples with Ollama {model}...")
    print("⏳ Streaming response (this may take 1-3 minutes)...\n")

    start_time = time.time()
    response_text = ""

    # Stream the response to show progress
    try:
        stream = client.chat(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            stream=True,
        )

        print("📝 Generation in progress", end="", flush=True)
        chunk_count = 0

        for chunk in stream:
            if 'message' in chunk and 'content' in chunk['message']:
                content = chunk['message']['content']
                response_text += content

                # Show progress dots every 10 chunks
                chunk_count += 1
                if chunk_count % 10 == 0:
                    print(".", end="", flush=True)

        elapsed = time.time() - start_time
        print(f"\n✅ Generation complete in {elapsed:.1f}s\n")

    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        return []

    # Parse JSON response
    try:
        # Extract JSON array from response
        json_match = re.search(r'\[[\s\S]*\]', response_text)
        if json_match:
            synthetic_examples = json.loads(json_match.group(0))
            print(f"✅ Successfully parsed {len(synthetic_examples)} synthetic examples")
            return synthetic_examples
        else:
            print("❌ Could not find JSON array in response")
            print("Raw response (first 500 chars):")
            print(response_text[:500])
            return []
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing JSON: {e}")
        print("Raw response (first 500 chars):")
        print(response_text[:500])
        return []


def load_seed_examples(path: str = "data/seed_examples.json") -> List[Dict[str, Any]]:
    """Load seed examples from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_synthetic_dataset(
    examples: List[Dict[str, Any]],
    path: str = "data/synthetic_dataset.json"
):
    """Save synthetic examples to JSON file."""
    with open(path, 'w') as f:
        json.dump(examples, f, indent=2)
    print(f"💾 Saved {len(examples)} examples to {path}")


def main():
    """Generate and save synthetic dataset."""
    # Load seed examples
    seed_examples = load_seed_examples("../data/seed_examples.json")
    print(f"Loaded {len(seed_examples)} seed examples\n")

    # Generate synthetic examples
    synthetic_examples = generate_synthetic_examples(seed_examples, num_examples=15)

    if synthetic_examples:
        # Save to file
        save_synthetic_dataset(synthetic_examples, "../data/synthetic_dataset.json")

        # Show samples
        print("\nSample synthetic examples:")
        for i, ex in enumerate(synthetic_examples[:3], 1):
            print(f"\n{i}. {ex['description']}")
            print(f"   Category: {ex['expected_category']}")
            print(f"   Expected: {'✅ Correct' if ex['expected_is_correct'] else '❌ Incorrect'}")
            print(f"   Question: {ex['question'][:100]}...")
    else:
        print("⚠️  No synthetic examples generated")


if __name__ == "__main__":
    main()
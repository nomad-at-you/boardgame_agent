"""Evaluation system with manual and synthetic examples."""
import os
import json
from typing import List, Dict
from pathlib import Path
from dotenv import load_dotenv
from llama_index.llms.ollama import Ollama

load_dotenv()

# Project root is parent of src/
PROJECT_ROOT = Path(__file__).parent.parent


# Valid categories
CATEGORIES = ["BoardGameSetup", "Combat", "Scenario", "Character"]

# Manual test examples (Phase 5)
MANUAL_EXAMPLES = [
    {
        "question": "hey can you remind me how initiative works again? i forgot",
        "expected_category": "Combat",
        "expected_contains": ["initiative", "card"],
        "description": "Casual question about initiative mechanics",
    },
    {
        "question": "so like, if my friend is standing in a hex can i just walk through it or nah?",
        "expected_category": "Character",
        "expected_is_correct": True,
        "expected_contains": ["ally", "move"],
        "description": "Casual question about movement through ally hexes",
    },
    {
        "question": "wait so if i use two cards with 20 and 30 initiative my total initiative is 50 right? that's how it works?",
        "expected_category": "Combat",
        "expected_is_correct": False,
        "expected_contains": ["initiative", "lower"],
        "description": "Common misconception phrased conversationally",
    },
]


def load_prompt_template(filename: str) -> str:
    """Load prompt template from prompts folder."""
    prompt_path = Path(__file__).parent.parent / "prompts" / filename
    with open(prompt_path, 'r') as f:
        return f.read()


def generate_synthetic_examples(count: int = 15, save_path: str = "data/synthetic_dataset.json") -> List[Dict]:
    """Generate synthetic test examples iteratively with validation.

    Args:
        count: Number of synthetic examples to generate
        save_path: Path to save generated examples

    Returns:
        List of generated examples
    """
    llm = Ollama(model=os.getenv("LLM_MODEL", "qwen3:4b"))
    synthetic_examples = []

    # Load prompt template from file
    prompt_template = load_prompt_template("synthetic_question_generation.txt")

    print(f"Generating {count} synthetic examples...")

    for i in range(count):
        category = CATEGORIES[i % len(CATEGORIES)]

        try:
            prompt = prompt_template.format(category=category, num=i+1)
            response = llm.complete(prompt)

            # Parse JSON
            response_text = str(response).strip()
            if response_text.startswith("```"):
                lines = response_text.split('\n')
                response_text = '\n'.join(lines[1:-1])

            start = response_text.find('{')
            end = response_text.rfind('}')
            if start != -1 and end != -1:
                response_text = response_text[start:end+1]

            example = json.loads(response_text)

            # Validate required fields
            required = ["question", "expected_category", "description"]
            if all(field in example for field in required):
                synthetic_examples.append(example)
                print(f"✓ Generated example {i+1}/{count}: {example['question'][:60]}...")
            else:
                print(f"✗ Skipped example {i+1} - missing required fields")

        except Exception as e:
            print(f"✗ Error generating example {i+1}: {str(e)}")
            continue

    # Resolve save path relative to project root
    if not Path(save_path).is_absolute():
        save_path = str(PROJECT_ROOT / save_path)

    # Save to file
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(synthetic_examples, f, indent=2)

    print(f"\nGenerated {len(synthetic_examples)} examples, saved to {save_path}")
    return synthetic_examples


def evaluate_agent(agent, examples: List[Dict]) -> Dict:
    """Run evaluation and calculate accuracy.

    Args:
        agent: GloomhavenAgent instance
        examples: List of test examples

    Returns:
        Dict with evaluation results
    """
    results = {
        "total": len(examples),
        "correct": 0,
        "category_correct": 0,
        "contains_keywords": 0,
        "details": []
    }

    print(f"\nEvaluating {len(examples)} examples...")

    for i, example in enumerate(examples):
        question = example["question"]
        print(f"\n[{i+1}/{len(examples)}] {question}")

        # Query agent
        response = agent.query(question)

        # Check category match
        category_match = False
        if "expected_category" in example:
            category_match = response["category"].lower() == example["expected_category"].lower()
            if category_match:
                results["category_correct"] += 1

        # Check expected keywords in explanation
        keywords_found = False
        if "expected_contains" in example:
            explanation_lower = response["explanation"].lower()
            keywords = example["expected_contains"]
            keywords_found = any(kw.lower() in explanation_lower for kw in keywords)
            if keywords_found:
                results["contains_keywords"] += 1

        # Check is_correct field if expected
        is_correct_match = True
        if "expected_is_correct" in example:
            is_correct_match = response.get("is_correct") == example["expected_is_correct"]

        # Overall correctness: category matches AND keywords found AND is_correct matches
        is_correct = (
            category_match
            and (keywords_found if "expected_contains" in example else True)
            and is_correct_match
        )
        if is_correct:
            results["correct"] += 1

        # Store details
        result_detail = {
            "question": question,
            "response_category": response["category"],
            "expected_category": example.get("expected_category", "N/A"),
            "category_match": category_match,
            "keywords_found": keywords_found,
            "confidence": response["confidence"],
            "is_correct": is_correct,
        }
        results["details"].append(result_detail)

        status = "✓" if is_correct else "✗"
        print(f"  {status} Category: {response['category']} (expected: {example.get('expected_category', 'N/A')})")
        print(f"    Confidence: {response['confidence']:.3f}")

    # Calculate accuracy
    results["accuracy"] = results["correct"] / results["total"] if results["total"] > 0 else 0.0
    results["category_accuracy"] = results["category_correct"] / results["total"] if results["total"] > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"Results: {results['correct']}/{results['total']} correct ({results['accuracy']:.1%})")
    print(f"Category accuracy: {results['category_correct']}/{results['total']} ({results['category_accuracy']:.1%})")
    print(f"{'='*60}")

    return results
"""
CLI utility for evaluating answer relevance and faithfulness in RAG outputs.

Provides a command-line interface to score questions, answers, and ground-truth contexts
using built-in relevance and faithfulness metrics. Input and output files are formatted as JSONL.

Usage:
    python -m src.eval_cli --input questions.jsonl --output results.jsonl [--faithfulness]
    python -m src.main --input questions.jsonl --output results.jsonl [--faithfulness]
"""
import argparse
import json
from typing import List, Dict, Any, Optional
from src.answer_relevance_scorer import answer_relevance_score
from src.answer_faithfulness_scorer import answer_faithfulness_score


def load_questions(path: str) -> List[Dict[str, Any]]:
    """
    Load questions and ground-truth contexts from a JSONL file.
    Each line: {"question": str, "answer": str, "ground_truth": str}
    """
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def save_results(path: str, results: List[Dict[str, Any]]) -> None:
    """
    Save evaluation results to a JSONL file.
    """
    with open(path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')


def evaluate_item(item: Dict[str, Any], include_faithfulness: bool = False) -> Dict[str, Any]:
    """
    Score a single question, answer, and ground-truth entry.
    Supports 'ground_truth', 'context', or 'contexts' keys and handles list inputs.
    """
    question = item.get('question', '')
    answer = item.get('answer', '')
    ground_truth = item.get('ground_truth') or item.get('context') or item.get('contexts') or ''

    if isinstance(ground_truth, list):
        ground_truth = " ".join(str(c) for c in ground_truth if c)

    result = {
        'question': question,
        'answer': answer,
        'ground_truth': ground_truth,
        'relevance_score': answer_relevance_score(question, answer, ground_truth),
    }
    if include_faithfulness:
        result['faithfulness_score'] = answer_faithfulness_score(answer, ground_truth)
    return result


def evaluate_batch(items: List[Dict[str, Any]], include_faithfulness: bool = False) -> List[Dict[str, Any]]:
    """
    Score a list of question, answer, and ground-truth items.
    """
    return [evaluate_item(item, include_faithfulness=include_faithfulness) for item in items]


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for evaluation CLI.
    """
    parser = argparse.ArgumentParser(
        description="RAG Evaluation CLI: answer-relevance & faithfulness scoring"
    )
    parser.add_argument(
        '--input', '-i', required=True,
        help='Path to JSONL file with question, answer, ground_truth'
    )
    parser.add_argument(
        '--output', '-o', required=True,
        help='Path to write scored results (JSONL)'
    )
    parser.add_argument(
        '--faithfulness', action='store_true',
        help='Include answer faithfulness scoring'
    )
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()
    items = load_questions(args.input)
    results = evaluate_batch(items, include_faithfulness=args.faithfulness)
    save_results(args.output, results)
    print(f"Scored {len(results)} examples. Output written to {args.output}")


if __name__ == '__main__':
    main()

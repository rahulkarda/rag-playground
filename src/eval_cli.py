"""
CLI utility for evaluating answer relevance and faithfulness in RAG outputs.

Provides a command-line interface to score questions, answers, and ground-truth contexts
using built-in relevance and faithfulness metrics. Input and output files are formatted as JSONL.

Usage:
    python -m src.eval_cli --input questions.jsonl --output results.jsonl [--faithfulness] [--min-relevance 0.5] [--min-faithfulness 0.5]
    python -m src.main --input questions.jsonl --output results.jsonl [--faithfulness]
"""
import argparse
json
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


def extract_ground_truth(item: Dict[str, Any]) -> str:
    """
    Extract ground-truth context from item supporting multiple key aliases and types.
    """
    raw_truth = item.get('ground_truth') or item.get('context') or item.get('contexts') or ''
    if isinstance(raw_truth, list):
        return " ".join(str(c) for c in raw_truth if c)
    return str(raw_truth)


def evaluate_item(item: Dict[str, Any], include_faithfulness: bool = False) -> Dict[str, Any]:
    """
    Score a single question, answer, and ground-truth entry.
    Supports 'ground_truth', 'context', or 'contexts' keys and handles list inputs.
    """
    question = item.get('question', '')
    answer = item.get('answer', '')
    ground_truth = extract_ground_truth(item)

    result = {
        'question': question,
        'answer': answer,
        'ground_truth': ground_truth,
        'relevance_score': answer_relevance_score(question, answer, ground_truth),
    }
    if include_faithfulness:
        result['faithfulness_score'] = answer_faithfulness_score(answer, ground_truth)
    return result


def evaluate_batch(
    items: List[Dict[str, Any]],
    include_faithfulness: bool = False,
    min_relevance: Optional[float] = None,
    min_faithfulness: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Score a list of question, answer, and ground-truth items.
    Optionally filter results with relevance or faithfulness score below thresholds.
    """
    results = [evaluate_item(item, include_faithfulness=include_faithfulness) for item in items]
    if min_relevance is not None:
        results = [r for r in results if r.get('relevance_score', 0.0) >= min_relevance]
    if min_faithfulness is not None:
        results = [r for r in results if r.get('faithfulness_score', 0.0) >= min_faithfulness]
    return results


def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute aggregate statistics (count, mean relevance, mean faithfulness) for evaluation results.
    """
    if not results:
        return {"count": 0, "mean_relevance": 0.0}

    relevance_scores = [r["relevance_score"] for r in results if "relevance_score" in r]
    mean_rel = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0

    summary: Dict[str, Any] = {
        "count": len(results),
        "mean_relevance": round(mean_rel, 4),
    }

    faithfulness_scores = [r["faithfulness_score"] for r in results if "faithfulness_score" in r]
    if faithfulness_scores:
        mean_faith = sum(faithfulness_scores) / len(faithfulness_scores)
        summary["mean_faithfulness"] = round(mean_faith, 4)

    return summary


def format_summary(summary: Dict[str, Any]) -> str:
    """
    Format evaluation summary metrics into a readable string.
    """
    if summary.get("count", 0) == 0:
        return "Summary: 0 examples evaluated."

    summary_str = f"Summary: mean_relevance={summary['mean_relevance']:.4f}"
    if "mean_faithfulness" in summary:
        summary_str += f", mean_faithfulness={summary['mean_faithfulness']:.4f}"
    return summary_str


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
    parser.add_argument(
        '--min-relevance', type=float, default=None,
        help='Optional minimum relevance threshold to filter results'
    )
    parser.add_argument(
        '--min-faithfulness', type=float, default=None,
        help='Optional minimum faithfulness threshold to filter results'
    )
    return parser.parse_args(args)


def main() -> None:
    args = parse_args()
    items = load_questions(args.input)
    results = evaluate_batch(
        items,
        include_faithfulness=args.faithfulness,
        min_relevance=args.min_relevance,
        min_faithfulness=args.min_faithfulness,
    )
    save_results(args.output, results)
    summary = compute_summary(results)

    print(f"Scored {len(results)} examples. Output written to {args.output}")
    if summary["count"] > 0:
        print(format_summary(summary))


if __name__ == '__main__':
    main()

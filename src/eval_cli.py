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
from src.answer_relevance_scorer import answer_relevance_score
from src.answer_faithfulness_scorer import answer_faithfulness_score


def load_questions(path):
    """
    Load questions and ground-truth contexts from a JSONL file.
    Each line: {"question": str, "answer": str, "ground_truth": str}
    """
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def evaluate_item(item, include_faithfulness=False):
    """
    Score a single question, answer, and ground-truth entry.
    """
    q = item.get('question', '')
    ans = item.get('answer', '')
    gt = item.get('ground_truth', '')

    result = {
        'question': q,
        'answer': ans,
        'ground_truth': gt,
        'relevance_score': answer_relevance_score(q, ans, gt)
    }
    if include_faithfulness:
        result['faithfulness_score'] = answer_faithfulness_score(ans, gt)
    return result


def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation CLI: answer-relevance & faithfulness scoring")
    parser.add_argument('--input', '-i', required=True,
                        help='Path to JSONL file with question, answer, ground_truth')
    parser.add_argument('--output', '-o', required=True,
                        help='Path to write scored results (JSONL)')
    parser.add_argument('--faithfulness', action='store_true',
                        help='Include answer faithfulness scoring')
    args = parser.parse_args()

    items = load_questions(args.input)
    results = [evaluate_item(item, include_faithfulness=args.faithfulness) for item in items]

    with open(args.output, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    print(f"Scored {len(results)} examples. Output written to {args.output}")

if __name__ == '__main__':
    main()

import tempfile
import pytest
from unittest.mock import patch
from src.eval_cli import (
    load_questions,
    save_results,
    evaluate_item,
    evaluate_batch,
    compute_summary,
    parse_args,
)


def test_compute_summary_empty():
    summary = compute_summary([])
    assert summary == {"count": 0, "mean_relevance": 0.0}


def test_compute_summary_with_faithfulness():
    results = [
        {"relevance_score": 0.8, "faithfulness_score": 0.6},
        {"relevance_score": 0.4, "faithfulness_score": 1.0},
    ]
    summary = compute_summary(results)
    assert summary["count"] == 2
    assert summary["mean_relevance"] == pytest.approx(0.6)
    assert summary["mean_faithfulness"] == pytest.approx(0.8)


def test_compute_summary_without_faithfulness():
    results = [
        {"relevance_score": 0.75},
        {"relevance_score": 0.85},
    ]
    summary = compute_summary(results)
    assert summary["count"] == 2
    assert summary["mean_relevance"] == pytest.approx(0.8)
    assert "mean_faithfulness" not in summary


@patch("src.eval_cli.answer_relevance_score", return_value=0.85)
@patch("src.eval_cli.answer_faithfulness_score", return_value=0.90)
def test_evaluate_item(mock_faith, mock_rel):
    item = {"question": "What is RAG?", "answer": "Retrieval Augmented Gen", "ground_truth": "Context here"}
    res = evaluate_item(item, include_faithfulness=True)
    assert res["relevance_score"] == 0.85
    assert res["faithfulness_score"] == 0.90
    assert res["question"] == "What is RAG?"


@patch("src.eval_cli.answer_relevance_score", side_effect=[0.4, 0.9])
def test_evaluate_batch_min_relevance(mock_rel):
    items = [
        {"question": "Q1", "answer": "A1", "ground_truth": "G1"},
        {"question": "Q2", "answer": "A2", "ground_truth": "G2"},
    ]
    results = evaluate_batch(items, min_relevance=0.5)
    assert len(results) == 1
    assert results[0]["question"] == "Q2"
    assert results[0]["relevance_score"] == 0.9


def test_load_and_save_results():
    with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".jsonl") as f:
        path = f.name

    data = [{"question": "Q1", "answer": "A1", "ground_truth": "G1"}]
    save_results(path, data)
    loaded = load_questions(path)
    assert loaded == data


def test_parse_args():
    args = parse_args([
        "--input", "in.jsonl",
        "--output", "out.jsonl",
        "--faithfulness",
        "--min-relevance", "0.5",
    ])
    assert args.input == "in.jsonl"
    assert args.output == "out.jsonl"
    assert args.faithfulness is True
    assert args.min_relevance == 0.5

from unittest.mock import MagicMock, patch


def test_build_ragas_dataset_from_samples():
    from rag_memory.evaluation.ragas_eval import build_ragas_dataset

    samples = [
        {
            "question": "Where does Paul work?",
            "answer": "Paul works at KrishAI Technologies.",
            "contexts": ["Paul is an ML researcher at KrishAI."],
            "ground_truth": "KrishAI Technologies",
        }
    ]
    dataset = build_ragas_dataset(samples)
    assert len(dataset) == 1
    assert "question" in dataset.column_names


def test_run_ragas_eval_calls_evaluate():
    with patch("rag_memory.evaluation.ragas_eval.evaluate") as mock_eval:
        mock_result = MagicMock()
        mock_df = MagicMock()
        mock_df.mean.return_value.to_dict.return_value = {
            "faithfulness": 0.85,
            "answer_relevancy": 0.90,
            "context_precision": 0.80,
            "context_recall": 0.75,
        }
        mock_result.to_pandas.return_value = mock_df
        mock_eval.return_value = mock_result

        from rag_memory.evaluation.ragas_eval import run_ragas_eval
        samples = [
            {
                "question": "What is RAG?",
                "answer": "RAG is Retrieval-Augmented Generation.",
                "contexts": ["RAG combines retrieval with generation."],
                "ground_truth": "Retrieval-Augmented Generation",
            }
        ]
        result = run_ragas_eval(samples)
        mock_eval.assert_called_once()
        assert result is not None
        assert "faithfulness" in result

from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset
from openai import OpenAI
from ragas import evaluate
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag_memory.config import get_settings

logger = logging.getLogger(__name__)

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def build_ragas_dataset(samples: list[dict[str, Any]]) -> Dataset:
    """Build a HuggingFace Dataset from evaluation samples.

    Each sample must have: question, answer, contexts (list[str]), ground_truth.
    """
    return Dataset.from_list(samples)


def run_ragas_eval(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Run RAGAS evaluation. Returns metric name → score dict."""
    settings = get_settings()
    api_key = settings.openai_api_key.get_secret_value()

    client = OpenAI(api_key=api_key)
    llm = llm_factory(settings.openai_llm_model, client=client)
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model, client=client
    )

    dataset = build_ragas_dataset(samples)
    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=llm,
        embeddings=embeddings,
    )

    scores = result.to_pandas().mean().to_dict()
    logger.info("RAGAS scores: %s", scores)
    return scores

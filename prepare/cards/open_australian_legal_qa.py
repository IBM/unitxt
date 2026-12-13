from unitxt import add_to_catalog
from unitxt.blocks import (
    LoadHF,
    SplitRandomMix,
    TaskCard,
)
from unitxt.collections_operators import Wrap
from unitxt.operators import Copy, ListFieldValues, Set, Shuffle
from unitxt.test_utils.card import test_card

# Download the small JSONL file in full, avoiding Hub split discovery and
# streaming range reads while inferring the schema.
dataset_url = "https://huggingface.co/datasets/isaacus/open-australian-legal-qa/resolve/main/qa.jsonl"

card = TaskCard(
    loader=LoadHF(
        path="json",
        data_files={"train": dataset_url},
        streaming=False,
    ),
    preprocess_steps=[
        SplitRandomMix(
            {"train": "train[0.5]", "validation": "train[0.2]", "test": "train[0.3]"}
        ),
        Shuffle(),
        Copy(
            field_to_field={
                "source/text": "contexts",
                "answer": "reference_answers",
                "source/citation": "contexts_ids",
            }
        ),
        ListFieldValues(fields=["reference_answers"], to_field="reference_answers"),
        ListFieldValues(fields=["contexts"], to_field="contexts"),
        ListFieldValues(fields=["contexts_ids"], to_field="contexts_ids"),
    ],
    task="tasks.rag.response_generation",
    templates={"default": "templates.rag.response_generation.please_respond_chat"},
)

test_card(
    card,
    strict=True,
    demos_taken_from="test",
    metrics=[
        "metrics.rag.response_generation.answer_correctness.token_recall",
        "metrics.rag.response_generation.faithfulness.token_k_precision",
        "metrics.rag.response_generation.answer_relevance.token_recall",
    ],
)
add_to_catalog(
    card, "cards.rag.response_generation.train.open_australian_legal_qa", overwrite=True
)


card = TaskCard(
    loader=LoadHF(
        path="json",
        data_files={"train": dataset_url},
        streaming=False,
    ),
    preprocess_steps=[
        SplitRandomMix(
            {"train": "train[0.5]", "validation": "train[0.2]", "test": "train[0.3]"}
        ),
        Shuffle(),
        Set({"context_type": "legal document"}),
        Copy(field="source/text", to_field="context/body"),
        Copy(field="source/citation", to_field="context/title"),
        Wrap(field="answer", inside="list", to_field="answers"),
    ],
    task="tasks.qa.with_context",
    templates="templates.qa.with_context.all",
)

test_card(
    card,
    strict=True,
    demos_taken_from="test",
)
add_to_catalog(card, "cards.open_australian_legal_qa", overwrite=True)

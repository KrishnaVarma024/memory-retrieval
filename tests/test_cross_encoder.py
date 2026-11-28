"""The cross-encoder wrapper, checked with a tiny randomly initialised BERT: no download, no network."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from memret.rerank import MINILM_L6, CrossEncoder, RerankerSpec  # noqa: E402

WORDS = ["the", "heart", "rate", "pulse", "lower", "how", "to", "my", "reduce", "a", "b", "c"]


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS])}
    tokenizer = transformers.BertTokenizer(vocab=vocab)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=16, max_position_embeddings=32, num_labels=1)
    model = transformers.BertForSequenceClassification(config)
    return CrossEncoder(RerankerSpec("tiny", "0", 0), 16, batch_size=2, model=model, tokenizer=tokenizer)


def test_scores_come_back_in_the_order_given_whatever_the_batching(tiny):
    pairs = [("how to lower my pulse", "a b c a b c a b c"), ("heart", "rate"), ("pulse", "the heart rate")]
    together = tiny.score(pairs)
    one_by_one = np.concatenate([tiny.score([p]) for p in pairs])
    unsorted = tiny.score(pairs, sort_by_length=False)
    np.testing.assert_allclose(together, one_by_one, atol=1e-5)
    np.testing.assert_allclose(together, unsorted, atol=1e-5)


def test_the_score_is_the_classifier_logit(tiny):
    enc = tiny.tokenizer(["pulse"], ["the heart rate"], return_tensors="pt")
    with torch.inference_mode():
        logit = tiny.model(**enc).logits[0, 0].item()
    assert tiny.score([("pulse", "the heart rate")])[0] == pytest.approx(logit, abs=1e-5)


def test_long_pairs_are_cut_to_max_length(tiny):
    long = " ".join(["heart"] * 100)
    assert tiny.token_counts([("pulse", long), (long, "rate")]) == [16, 16]  # the document, or a long query, is cut
    assert tiny.score([("pulse", long)]).shape == (1,)


def test_empty_input(tiny):
    assert tiny.score([]).shape == (0,)


def test_the_shipped_models_are_pinned_to_a_commit():
    assert len(MINILM_L6.revision) == 40

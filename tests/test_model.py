"""Tests for model loading rules, size measurement and the bidirectional-attention fix (tiny random models)."""

import io

import pytest
import torch
from transformers import LlamaConfig, LlamaModel

from embedding_bench.config import PRECISIONS, Config
from embedding_bench.models.bidirectional import make_bidirectional
from embedding_bench.models.embedding_model import LOAD_DTYPES, EmbeddingModel, _ByteCounter


def _tiny_llama(attn: str) -> LlamaModel:
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, attn_implementation=attn)
    return LlamaModel(config).eval()


def _first_token_sees_later_tokens(model: LlamaModel) -> bool:
    """Change a later token and report whether the first real token's output changes (left-padded batch)."""
    ids = torch.tensor([[0, 0, 5, 6, 7, 8], [5, 6, 7, 8, 9, 10]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    changed = ids.clone()
    changed[:, 4] = 42
    with torch.no_grad():
        before = model(input_ids=ids, attention_mask=mask).last_hidden_state
        after = model(input_ids=changed, attention_mask=mask).last_hidden_state
    return not torch.allclose(before[0, 2], after[0, 2]) and not torch.allclose(before[1, 0], after[1, 0])


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_plain_llama_is_causal(attn):
    assert not _first_token_sees_later_tokens(_tiny_llama(attn))


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_fix_makes_attention_bidirectional(attn):
    model = _tiny_llama(attn)
    make_bidirectional(model)
    assert _first_token_sees_later_tokens(model)


def test_fix_ignores_padding():
    """Padding tokens must not influence real tokens: same output with and without extra left padding."""
    model = _tiny_llama("sdpa")
    make_bidirectional(model)
    with torch.no_grad():
        short = model(input_ids=torch.tensor([[5, 6, 7]]), attention_mask=torch.tensor([[1, 1, 1]])).last_hidden_state
        padded = model(input_ids=torch.tensor([[0, 0, 5, 6, 7]]),
                       attention_mask=torch.tensor([[0, 0, 1, 1, 1]])).last_hidden_state
    assert torch.allclose(short[0], padded[0, 2:], atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_byte_counter_matches_in_memory_serialization(dtype):
    state = torch.nn.Linear(300, 200).to(dtype).state_dict()
    buffer, counter = io.BytesIO(), _ByteCounter()
    torch.save(state, buffer)
    torch.save(state, counter)
    assert counter.count == buffer.getbuffer().nbytes


def test_every_precision_has_a_load_dtype():
    assert set(LOAD_DTYPES) == set(PRECISIONS)


@pytest.fixture(scope="module")
def model_with_dense_head(tmp_path_factory):
    """A tiny random BERT with pooling and a Dense projection, saved as a SentenceTransformer folder."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Dense, Pooling, Transformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    root = tmp_path_factory.mktemp("dense")
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c"]), encoding="utf-8")
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32)).save_pretrained(root / "bert")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(root / "bert")
    SentenceTransformer(modules=[Transformer(str(root / "bert")), Pooling(16), Dense(16, 8)]).save(str(root / "st"))
    return root / "st"


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_half_precisions_also_cast_modules_after_the_transformer(model_with_dense_head, precision, tmp_path):
    """`dtype` only reaches the Hugging Face model; sentence-transformers casts the modules after it (5.7 does,
    on load). Guards against an upgrade that stops doing so, which would fail every fp16/bf16 row."""
    model = EmbeddingModel.load(str(model_with_dense_head), precision, Config(device="cpu", cache_dir=tmp_path))
    dense = model._network[2]
    assert next(dense.parameters()).dtype == LOAD_DTYPES[precision]
    assert model.encode_documents(["a b", "c"]).shape == (2, 8)  # fp32 Dense on half inputs would fail here


def test_int8_refuses_gpu_before_loading_anything():
    with pytest.raises(RuntimeError, match="only runs on CPU"):
        EmbeddingModel.load("org/never-downloaded", "int8", Config(device="cuda:0"))


def test_count_tokens_truncates_to_max_seq_length():
    from types import SimpleNamespace

    calls = {}

    def tokenizer(texts, **kwargs):
        calls.update(kwargs)
        return {"input_ids": [[1, 2, 3] for _ in texts]}

    model = EmbeddingModel(SimpleNamespace(tokenizer=tokenizer, max_seq_length=256), batch_size=4)
    assert model.count_tokens(["a", "bb"]) == 6
    assert calls["truncation"] is True and calls["max_length"] == 256 and calls["padding"] is False

"""The evaluation datasets: published retrieval benchmarks, downloaded from Hugging Face on first use.

Except for `nq`, each is a test collection from BEIR (Thakur et al., NeurIPS 2021 Datasets and Benchmarks),
the retrieval suite also used by MTEB (Muennighoff et al., EACL 2023), in MTEB's Hugging Face copy: a
corpus, queries and graded relevance judgements (qrels). Every copy is pinned to the commit that was
checked, so a later upload cannot change the numbers. Imports nothing heavy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    hf_id: str
    revision: str
    split: str  # the qrels split evaluated (BEIR's test split; MS MARCO's is dev)
    domain: str
    paper: str
    queries: int  # judged queries in the split, before sampling
    corpus: int  # documents in the full corpus, before sampling
    kind: str = "beir"  # "beir": corpus + queries + qrels; "pairs": (query, answer) pairs
    # The corpus holds each query's own text under the query's id (ArguAna); as in BEIR, it is never
    # retrieved for that query. Not set elsewhere: in FiQA a query id can equal an unrelated document's id.
    exclude_self: bool = False


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("nq", "sentence-transformers/natural-questions", "f9e894e1081e206e577b4eaa9ee6de2b06ae6f17",
                "train", "open-domain QA over Wikipedia", "Natural Questions (Kwiatkowski et al., TACL 2019)",
                queries=100_231, corpus=100_231, kind="pairs"),
    DatasetSpec("msmarco", "mteb/msmarco", "49b09e5f3736c430f448d07150a5c2d425c24ce3", "dev",
                "web search, real Bing queries", "MS MARCO (Nguyen et al., 2016)",
                queries=6_980, corpus=8_841_823),
    DatasetSpec("hotpotqa", "mteb/hotpotqa", "60b39fafe9b0b81ce6be80c295de49ace5b7a14e", "test",
                "multi-hop QA over Wikipedia", "HotpotQA (Yang et al., EMNLP 2018)",
                queries=7_405, corpus=5_233_329),
    DatasetSpec("fiqa", "mteb/fiqa", "5e59eeb3a7df6b85882112b747008547c21587ea", "test",
                "financial opinion QA", "FiQA-2018 (Maia et al., WWW 2018)",
                queries=648, corpus=57_638),
    DatasetSpec("scifact", "mteb/scifact", "cf10ab6856b15b0e670ef8ae5dae4e266c12d035", "test",
                "scientific claim verification", "SciFact (Wadden et al., EMNLP 2020)",
                queries=300, corpus=5_183),
    DatasetSpec("nfcorpus", "mteb/nfcorpus", "52ac3f19d3449632d9f00aab0ad34a110fc03816", "test",
                "medical / nutrition, graded relevance", "NFCorpus (Boteva et al., ECIR 2016)",
                queries=323, corpus=3_633),
    DatasetSpec("scidocs", "mteb/scidocs", "490848228d0a9ca7a7244f5e77d8fe33e6df6974", "test",
                "scientific citation prediction", "SCIDOCS (Cohan et al., ACL 2020)",
                queries=1_000, corpus=25_657),
    DatasetSpec("arguana", "mteb/arguana", "6c1bcf74b13dfd823aff056b79d4d93e702f19c7", "test",
                "counter-argument retrieval", "ArguAna (Wachsmuth et al., ACL 2018)",
                queries=1_406, corpus=8_674, exclude_self=True),
    DatasetSpec("quora", "mteb/quora", "7f060c1bdc9b3d5161eecc05aa59921bca4dd185", "test",
                "duplicate-question retrieval", "Quora Question Pairs (Iyer et al., 2017)",
                queries=10_000, corpus=522_931),  # this copy already has the queries removed from the corpus
)

DEFAULT_DATASETS = tuple(spec.key for spec in DATASETS)


def find_dataset(key: str) -> DatasetSpec:
    for spec in DATASETS:
        if spec.key == key.strip().lower():
            return spec
    raise ValueError(f"unknown dataset {key!r}; choose from {list(DEFAULT_DATASETS)} or 'all'")


def expand_datasets(requested: list[str]) -> tuple[str, ...]:
    """Replace 'all' with every dataset and check the keys; keep order, drop repeats."""
    expanded: list[str] = []
    for item in requested:
        keys = DEFAULT_DATASETS if item.strip().lower() == "all" else (find_dataset(item).key,)
        expanded.extend(key for key in keys if key not in expanded)
    return tuple(expanded)

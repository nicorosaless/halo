"""The offline BM25 reference: tokenizer and ranking, no clones."""

from research.external.locbench import bm25_baseline as BM


def test_tokens_split_identifiers():
    t = set(BM.tokens("parseConfigFile failed in http_client.Request"))
    assert {"parseconfigfile", "parse", "config", "file", "http_client", "http", "client", "request"} <= t
    assert "in" not in t


def test_bm25_ranks_matching_document_first_and_is_deterministic():
    docs = {
        "pkg/config.py": BM.tokens("pkg config def load_config(path): parse yaml config"),
        "pkg/server.py": BM.tokens("pkg server def serve(): listen socket"),
        "pkg/util.py": BM.tokens("pkg util def helper(): pass"),
    }
    q = BM.tokens("Crash in load_config when the yaml config is empty")
    ranked = BM.bm25_rank(q, docs)
    assert ranked[0] == "pkg/config.py"
    assert "pkg/util.py" not in ranked
    assert ranked == BM.bm25_rank(q, dict(reversed(list(docs.items()))))

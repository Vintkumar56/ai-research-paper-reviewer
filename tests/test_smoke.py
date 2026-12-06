def test_heavy_deps_import_and_torch_is_cpu():
    import faiss, langgraph, langchain_ollama, sentence_transformers, pymupdf4llm, yaml  # noqa: F401
    import torch

    assert "+cpu" in torch.__version__ or not torch.cuda.is_available()

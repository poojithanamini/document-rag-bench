Retrieval-Augmented Generation (Lewis et al., 2020) combines a seq2seq generator with a dense vector retriever. Instead of storing all world knowledge in parameters, the model looks knowledge up in a non-parametric memory.

Dense Passage Retrieval (DPR) uses two BERT encoders, one for questions and one for passages, trained with in-batch negatives to place queries and documents in the same vector space. DPR outperformed BM25 on open-domain QA and became the standard for vector databases.

HyDE generates a hypothetical answer with an LLM and embeds that fake document instead of the question. Embedding similarity works better between answers than between a question and an answer.

Self-RAG augments the generator with reflection tokens so it can decide when to retrieve, judge passage relevance, and critique whether its answer is grounded, reducing hallucination and over-retrieval.

FLARE triggers retrieval actively during generation: it watches the confidence of upcoming tokens and searches only when the model is likely to hallucinate.

The Lost in the Middle study showed LLMs use evidence at the start and end of long prompts but ignore the middle, making reranking and context ordering essential in production RAG systems.

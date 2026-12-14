# LangChain

In this project I learn LangChain. First I run a small Hugging Face model and connect to Mistral with its API. Then I work with messages and prompt templates, and I build two agents: one that uses tools and one that answers questions about a pandas DataFrame. At the end I build a RAG chatbot over help center articles: load them, split them into chunks, create embeddings, search them with FAISS and keep the chat history for each session.

## Tasks

| # | Task | File | Status |
|---|---|---|---|
| 0 | Initialize Hugging Face LLM in LangChain | `0-initialize_hf.py` | Done |
| 1 | Load Mistral using LangChain | `1-load_mistral.py` | Done |
| 2 | Retrieve LLM Response | `2-get_llm_response.py` | Done |
| 3 | Build a Message Sequence | `3-message_sequence.py` | Done |
| 4 | Create and Use a Prompt Template | `4-prompt_template.py` | Done |
| 5 | Setup Chat-Style Prompt | `5-chat_prompt_template.py` | Done |
| 6 | Multi-Tool Agent | `6-tool_agent.py` | Done |
| 7 | Pandas DataFrame Agent | `7-dataframe_agent.py` | Done |
| 8 | (RAG) Document Loader | `8-load_documents.py` | Done |
| 9 | (RAG) Chunking | `9-chunking.py` | Done |
| 10 | (RAG) Load Embedding Model | `10-create_embeddings.py` | Done |
| 11 | (RAG) Create Vector Store | `11-create_faiss_vectorstore.py` | Done |
| 12 | (RAG) Get Answer Using Document Chain | `12-document_chain.py` | Done |
| 13 | (RAG) History-Aware Retriever | `13-history_aware_retriever.py` | Done |
| 14 | (RAG) Conversational Retrieval Chain | `14-conversational_retrieval_chain.py` | Done |
| 15 | (RAG) Session-Aware Q&A Chatbot | `15-session_aware_chat.py` | Done |

16 of 16 tasks complete.

## Dataset

- `precleaned-Telco-Customer-Churn.csv` — telecom customers and whether they left, used for task 7
- `ZendeskArticles/` — help-center articles in Markdown, used for tasks 8–15
- Models: `google/flan-t5-base` (task 0), `mistral-small-latest` through the Mistral API (tasks 1–7 and 12–15), `sentence-transformers/all-MiniLM-L6-v2` (tasks 10–15)

## Requirements

- Python 3.11, pycodestyle 2.14.0
- langchain 0.3.27, langchain-core 0.3.76, langchain-community 0.3.30, langchain-experimental 0.3.4, langchain-huggingface 0.3.1, langchain-mistralai 0.2.12, langchain-text-splitters 0.3.11
- faiss-cpu 1.12.0, sentence-transformers 5.1.0, transformers 4.56.1, wikipedia 1.4.0, tiktoken 0.11.0, sentencepiece 0.2.1, tabulate 0.9.0
- A Mistral API key in `MISTRAL_API_KEY`
- Every module and function documented
- Files start with `#!/usr/bin/env python3`, end with a newline, and are executable

## Author

Marcelo Rech — [github.com/marcelorech1983](https://github.com/marcelorech1983)

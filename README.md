# Deals Agent

**Deals Agent** is an automated agent that runs every 5 minutes to find deals worth taking.  
It continuously scans available sources, evaluates offers, and notifies you only when a deal meets valuable criteria.

## Features

- ⏱ Runs automatically every 5 minutes
- 🎯 Filters and selects only high-value deals
- 🧠 Intelligent decision logic for deal worthiness
- 🔎 Retrieval-Augmented Generation (RAG) support for frontier model lookup
- 📦 Modular and extensible architecture





Before running the agent, you must build the vector database used for frontier model retrieval.

vectorstore.py

This step:
- Processes documents
- Generates embeddings
- Stores them in a vector database
- Enables semantic retrieval during agent execution

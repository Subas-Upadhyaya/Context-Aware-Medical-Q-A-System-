

# MediBot: Context-Aware Medical Q&A System

A chatbot that answers medical questions from a reference book using Retrieval-Augmented Generation (RAG). It retrieves the most relevant passages from *The Gale Encyclopedia of Medicine* and asks a language model to answer from those passages.

> **Disclaimer:** This is a learning project, not a medical device. Its answers may be wrong, incomplete or out of date. Do not use it for diagnosis or treatment. Talk to a qualified health professional, and in an emergency contact local emergency services.

## How it works

1. **Index:** `create_memory_for_llm.py` loads the PDFs in `data/`, splits them into 500-character chunks (50 overlap), embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and saves a FAISS index.
2. **Retrieve:** for each question, the 3 closest chunks are pulled from the index.
3. **Answer:** the chunks and question go to the model, which is instructed to answer only from that context and to say when it doesn't know.

The web app shows each answer followed by the retrieved source passages. Each question is handled on its own: earlier chat messages are displayed but not sent to the model.

## Tech stack

Python 3.12, LangChain, FAISS, Hugging Face embeddings, Groq (web app), Mistral-7B via Hugging Face (command-line script), Streamlit.

## Project structure

```
medical-chatbot-main/
├── create_memory_for_llm.py     # Builds the FAISS index from PDFs
├── connect_memory_with_llm.py   # Command-line Q&A (Hugging Face)
├── medibot.py                   # Streamlit chat app (Groq)
├── data/                        # Source PDF
├── vectorstore/db_faiss/        # Prebuilt FAISS index
├── medical-chatbot-ppt.pdf      # Project slides
├── requirements.txt
├── Pipfile
└── Pipfile.lock
```

## Setup

```bash
git clone https://github.com/Subas-Upadhyaya/Context-Aware-Medical-Q-A-System-.git
cd Context-Aware-Medical-Q-A-System-/medical-chatbot-main
```

Install with [Pipenv](https://pipenv.pypa.io/en/latest/installation.html):

```bash
pipenv install
pipenv shell
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### API keys

| Variable | Needed for | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | `medibot.py` | https://console.groq.com/keys |
| `HF_TOKEN` | `connect_memory_with_llm.py` | https://huggingface.co/settings/tokens |

With Pipenv, put them in a `.env` file inside `medical-chatbot-main/`; `pipenv shell` loads it:

```
GROQ_API_KEY=your_key_here
HF_TOKEN=your_token_here
```

With pip, export them in your terminal, or uncomment the `load_dotenv` lines in the scripts. Never commit `.env`.

## Usage

Run all commands from `medical-chatbot-main/`, since the scripts use relative paths.

**Update the model first.** `medibot.py` uses `meta-llama/llama-4-maverick-17b-128e-instruct`, which [Groq scheduled for shutdown](https://console.groq.com/docs/deprecations) on 9 March 2026. Change `model_name` to Groq's recommended replacement:

```python
model_name="openai/gpt-oss-120b",
```

Start the web app:

```bash
streamlit run medibot.py
```

Or ask a single question from the terminal:

```bash
python connect_memory_with_llm.py
```

Rebuild the index (only needed if you change the PDFs in `data/`):

```bash
python create_memory_for_llm.py
```

**Security note:** the index includes a pickle file (`index.pkl`), and the scripts load it with `allow_dangerous_deserialization=True`. Only load indexes you built yourself or trust.

## Possible improvements

- User authentication
- Document upload from the UI
- Support for multiple documents
- Tests for the RAG pipeline
- Cleaner display of source citations



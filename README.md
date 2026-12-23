# Inside AI | Local learning API

Use Python 3.12. Open PowerShell in the extracted ai-lab folder.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest -v
    .\.venv\Scripts\python.exe -m uvicorn main:app --reload

On macOS/Linux use python3.12 and .venv/bin/python instead.
Open http://127.0.0.1:8000/docs and expand a route. Click Try it out, then Execute.
Keep the development server on localhost. No login, persistence or rate limits.

## 1. Follow the numbers

POST /inspect takes JSON. No Ollama or GPU required.

    {"prompt":"the capital of thailand is","steps":2,"trained":true}

Read trace[0]. Tokens are lowercase words, punctuation stays attached. IDs index
a table of 32-number vectors. Position vectors distinguish repeated words.
In tiny.py set breakpoints in encode, forward, train and generate.

* forward: for N tokens, x is N by 32. Each query scores every key.
  Masking future columns before softmax makes attention causal.
  Row i sums to 1 and weights the value vectors for token i.
  The last row shows which earlier tokens contributed to the last hidden vector.
  This is a mixing weight, not a full explanation of the decision.
* train: each word predicts the following word. The final target is <end>.
  Only the 32 by vocabulary-size output matrix learns, via gradient descent on
  cross-entropy. The embeddings and attention projections stay fixed.
  Training runs at startup. Loss is on training data, not a generalization score.
* generate: multiply the last hidden vector by W to get logits. Softmax turns
  these into probabilities. Only the top five are shown. Greedy decoding appends
  the highest-scoring token and repeats until <end> or the step limit.
  This teaching model omits multi-head attention, normalization and feed-forward blocks.

Try japan instead of thailand. Compare the final attention row and top5.
Set trained to false and steps to 1. All logits are zero, so ties pick <unk>.
Try "book a cinema" to see two plausible endings. Add training sentences in
CORPUS and restart. Keep each sentence under 64 words. Unknown words share one ID.

## 2. Ask a pretrained model

Install https://ollama.com/download and start Ollama. In another terminal run

    ollama pull gemma3:4b

If the Ollama service isn't running, start it with ollama serve.
POST /chat takes form fields. In Swagger leave unused fields unset.
PowerShell examples (run from a second terminal):

    curl.exe -F "prompt=What is a SQL index?" http://127.0.0.1:8000/chat
    curl.exe -F "prompt=Explain this query" -F "code=SELECT COUNT(*) FROM tickets" http://127.0.0.1:8000/chat
    curl.exe -F "prompt=Read this receipt" -F "photo=@receipt.jpg" http://127.0.0.1:8000/chat

Use your own JPEG, PNG or WebP up to 5 MiB and 16 MP. main.py resizes the
photo and encodes JPEG bytes as Base64 for transport. Ollama handles model-specific
vision encoding and generation. /chat reports token counts when available.
Each call starts fresh. /inspect is independent and cannot see Gemma's internals.
Tests simulate Ollama. Run the examples above for live integration checks.

Reference: https://docs.ollama.com/capabilities/vision

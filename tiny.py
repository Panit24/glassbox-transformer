"""Single-head causal attention with a trainable vocabulary projection."""
import numpy as np

CORPUS = [
    "the capital of thailand is bangkok",
    "the capital of japan is tokyo",
    "the capital of france is paris",
    "select * from tickets",
    "select id from payments",
    "book a cinema ticket",
    "book a cinema seat",
    "the capital of china is beijing",
    "the capital of england is london",
    "the capital of italy is rome",
]
VOCAB = ["<unk>", "<end>"] + sorted(set(" ".join(CORPUS).split()))
INDEX = {word: i for i, word in enumerate(VOCAB)}
D = 32
rng = np.random.default_rng(42)
embedding = rng.normal(size=(len(VOCAB), D))
position = rng.normal(scale=.12, size=(64, D))


def encode(text):
    return [INDEX.get(word, 0) for word in text.lower().split()]


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def forward(ids):
    x = embedding[ids] + position[:len(ids)]
    # Fixed identity projections for Q, K and V. Scale down self-similarity.
    q, k, v = x / 3, x, x
    scores = q @ k.T / np.sqrt(D)
    scores[np.triu_indices(len(ids), 1)] = -np.inf
    attention = softmax(scores)
    hidden = x + attention @ v
    return x, attention, hidden


def train(epochs=600): # Our robot studies the dataset 600 times.
    features, labels = [], []
    for sentence in CORPUS:
        ids = encode(sentence)
        features.extend(forward(ids)[2])
        labels.extend(ids[1:] + [INDEX["<end>"]])
    X = np.array(features)
    Y = np.eye(len(VOCAB))[labels]
    W = np.zeros((D, len(VOCAB)))
    loss = {}
    for step in range(epochs + 1):
        probs = softmax(X @ W)
        if step in (0, 10, 100, epochs):
            loss[step] = float(-np.sum(Y * np.log(probs + 1e-15)) / len(X))
        if step < epochs:
            W -= .25 * X.T @ (probs - Y) / len(X) # This is the weight update.
    return W, loss


weights, losses = train()


def generate(prompt, steps, trained):
    ids = encode(prompt)
    if not 1 <= len(ids) <= 48:
        raise ValueError("Enter 1 to 48 space-separated words.")
    W = weights if trained else np.zeros_like(weights)
    trace, output = [], []
    for _ in range(steps):
        x, attention, hidden = forward(ids)
        logits = hidden[-1] @ W
        p = softmax(logits)
        best = np.argsort(-p, kind="stable")[:5]
        token = VOCAB[best[0]]
        trace.append(dict(
            tokens=[VOCAB[i] for i in ids], ids=ids.copy(),
            last_embedding_plus_position=x[-1].tolist(),
            attention=attention.tolist(), last_hidden=hidden[-1].tolist(),
            top5=[dict(token=VOCAB[i], logit=float(logits[i]),
                       probability=float(p[i])) for i in best], chosen=token))
        if token == "<end>":
            break
        output.append(token)
        ids.append(int(best[0]))
    return dict(completion=" ".join(output), trained=trained,
                training_loss=losses, corpus=CORPUS, trace=trace)


import pickle
from pathlib import Path
import re

# Preserve identifiers such as:
# YOLO.train, load_state_dict, model.py, 8.4.7
TOKEN_PATTERN = re.compile(
    r"[a-zA-Z_][a-zA-Z0-9_]*"
    r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*"
    r"|[0-9]+(?:\.[0-9]+)*"
)

CAMEL_CASE_PATTERN = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\b)|"
    r"[A-Z]?[a-z]+|"
    r"[A-Z]+|"
    r"[0-9]+"
)

def tokenize(text: str) -> list[str]:
    tokens: list[str] = []

    for match in TOKEN_PATTERN.finditer(text):
        original_token = match.group(0)
        tokens.append(original_token.lower())

        # Split on separators, preserving repeated components.
        original_components = re.split(r"[._]+", original_token)

        for component in original_components:
            if not component:
                continue

            # Add individual components only when the original
            # identifier contains separators.
            if re.search(r"[._]", original_token):
                tokens.append(component.lower())

            # Extract CamelCase subterms.
            camel_parts = CAMEL_CASE_PATTERN.findall(component)
            if len(camel_parts) > 1:
                tokens.extend(part.lower() for part in camel_parts)

    return tokens


def load_index(index_path: Path):
    with index_path.open("rb") as f:
        data = pickle.load(f)

    return data["index"], data["records"]


index, records = load_index(
    Path("/home/eshanth/ultralytics_bot/ultralytics_agent/data/indexes/bm25/documentation_v1.pkl")
)

query = "How can I do Raytune optmisation for hyperparameters?"
scores = index.get_scores(tokenize(query))

ranked_indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True,
)

for idx in ranked_indices[:5]:
    print(f"\nScore: {scores[idx]:.4f}")
    print(records[idx].get("relative_path"))
    print(records[idx].get("content", "")[:1000])
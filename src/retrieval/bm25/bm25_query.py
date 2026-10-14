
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
    """
    Tokenize natural language and technical identifiers.

    Retains full identifiers and adds useful subterms.

    Example:
        load_state_dict
        -> load_state_dict, load, state, dict

        YOLO.train
        -> yolo.train, yolo, train
    """
    tokens = []

    for match in TOKEN_PATTERN.findall(text):
        token = match.lower()
        tokens.append(token)

        # Split dotted names and underscore-separated identifiers.
        components = re.split(r"[._]+", token)

        for component in components:
            if not component:
                continue

            tokens.append(component)

            # Split CamelCase if present in the original identifier.
            original_components = re.split(r"[._]+", match)
            original_index = components.index(component)

            if original_index < len(original_components):
                original = original_components[original_index]

                if original.lower() == component:
                    camel_parts = CAMEL_CASE_PATTERN.findall(original)
                    if len(camel_parts) > 1:
                        tokens.extend(
                            part.lower() for part in camel_parts
                        )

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

import pytest
import re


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




@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "YOLO.train",
            ["yolo.train", "yolo", "train"],
        ),
        (
            "load_state_dict",
            ["load_state_dict", "load", "state", "dict"],
        ),
        (
            "loadStateDict",
            ["loadstatedict", "load", "state", "dict"],
        ),
        (
            "model.py",
            ["model.py", "model", "py"],
        ),
        (
            "8.4.7",
            ["8.4.7", "8", "4", "7"],
        ),
        (
            "load_load_state",
            [
                "load_load_state",
                "load",
                "load",
                "state",
            ],
        ),
        (
            "Ray Tune optimization!",
            ["ray", "tune", "optimization"],
        ),
        (
            "",
            [],
        ),
        (
            "!!! ... ???",
            [],
        ),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_case_insensitive_tokenization():
    assert tokenize("YOLO.train") == tokenize("yolo.train")


def test_repeated_components_are_preserved():
    tokens = tokenize("load_load_state")

    assert tokens.count("load") == 2
    assert "load_load_state" in tokens
    assert "state" in tokens


def test_identifier_subterms_are_searchable():
    tokens = tokenize("load_state_dict")

    assert "load_state_dict" in tokens
    assert all(term in tokens for term in ("load", "state", "dict"))


if __name__ == '__main__':
    test_tokenize()
    test_case_insensitive_tokenization()
    test_identifier_subterms_are_searchable()
    test_repeated_components_are_preserved()
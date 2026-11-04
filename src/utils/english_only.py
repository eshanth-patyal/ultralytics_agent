import os
from pathlib import Path
import re
from langdetect import detect_langs, LangDetectException
from langdetect import DetectorFactory

# Make language detection reproducible
DetectorFactory.seed = 42


def is_english(text: str) -> bool:
    """Return True if text is English or cannot be classified confidently."""

    # Ignore whitespace and Markdown punctuation
    text = text.strip()

    # Avoid unreliable detection on very short text
    letters = re.findall(r"[^\W\d_]", text, flags=re.UNICODE)

    if len(letters) < 40:
        return True

    try:
        predictions = detect_langs(text)

        if not predictions:
            return True

        best = predictions[0]

        # Keep English
        if best.lang == "en":
            return True

        # Remove only when another language is detected confidently
        if best.prob >= 0.90:
            return False

        # Ambiguous: preserve
        return True

    except LangDetectException:
        return True


def filter_non_english_markdown(content: str):
    """Filter non-English paragraphs while preserving fenced code blocks."""

    lines = content.splitlines()

    kept = []
    removed = []

    paragraph = []
    in_code_block = False

    def flush_paragraph():
        nonlocal paragraph

        if not paragraph:
            return

        text = "\n".join(paragraph)

        if is_english(text):
            kept.extend(paragraph)
        else:
            removed.append(text)

        paragraph = []

    for line in lines:
        # Preserve fenced code blocks without language detection
        if line.lstrip().startswith("```") or line.lstrip().startswith("~~~"):
            flush_paragraph()
            kept.append(line)
            in_code_block = not in_code_block
            continue

        if in_code_block:
            kept.append(line)
            continue

        # Keep Markdown headings regardless of language
        if re.match(r"^\s{0,3}#{1,6}\s", line):
            flush_paragraph()
            kept.append(line)
            continue

        # Blank lines separate paragraphs
        if not line.strip():
            flush_paragraph()
            kept.append(line)
        else:
            paragraph.append(line)

    flush_paragraph()

    return "\n".join(kept), removed

def count_english_markdown_files(folder_path: str):
    folder = Path(folder_path)

    total_files = 0
    english_files = 0
    non_english_files = 0
    errors = []
    non_eng_paths = []
    for md_file in folder.rglob("*.md"):
        total_files += 1

        try:
            content = md_file.read_text(encoding="utf-8")
            kept, removed = filter_non_english_markdown(content)

            # A file is English if no paragraphs were removed
            if not removed:
                english_files += 1
            else:
                non_eng_paths.append(md_file)
                non_english_files += 1

        except Exception as e:
            errors.append((md_file, str(e)))

    print(f"Total Markdown files: {total_files}")
    print(f"English files:       {english_files}")
    print(f"Non-English files:   {non_english_files}")
    print(f"Files with errors:   {len(errors)}")
    for curr in non_eng_paths:
        print(curr)
    if errors:  
        print("\nFiles that could not be processed:")
        for file_path, error in errors:
            print(f"{file_path}: {error}")


if __name__ == "__main__":
    folder_path = "/home/eshanth/ultralytics_bot/ultralytics-8.4.7"
    count_english_markdown_files(folder_path)
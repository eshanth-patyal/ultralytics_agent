from pathlib import Path
import json
import yaml

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)



PROJECT_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics_agent")
REPO_ROOT = Path('/home/eshanth/ultralytics_bot/ultralytics-8.4.7')

CONFIG_PATH = PROJECT_ROOT / "config" / "chunking.yaml"
METADATA_PATH = PROJECT_ROOT / "metas_extension_wise" / "metas_MD.json"



with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)


chunking_config = config["chunking"]
splitter_config = chunking_config["recursive_splitter"]


HEADERS = [
    tuple(header)
    for header in chunking_config["headers"]
]



header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=HEADERS,
    strip_headers=chunking_config["strip_headers"],
)

chunk_splitter = RecursiveCharacterTextSplitter(
    chunk_size=splitter_config["chunk_size"],
    chunk_overlap=splitter_config["chunk_overlap"],
    length_function=len,
)



def chunk_markdown(metadata: dict) -> list[dict]:
    file_path = REPO_ROOT / metadata["relative_path"]

    print(f"Processing: {file_path}")

    content = file_path.read_text(encoding="utf-8")


    sections = header_splitter.split_text(content)


    chunks = chunk_splitter.split_documents(sections)

    output = []

    for i, chunk in enumerate(chunks):

        chunk_data = {
            "doc_id": metadata["doc_id"],
            "chunk_id": f'{metadata["doc_id"]}_{i:04d}',

            "relative_path": metadata["relative_path"],
            "file_name": metadata['file_name'],
            "source_type": config["output"]["source_type"],

            "chunk_index": i,
            "content": chunk.page_content,

            # Useful for later debugging / analysis
            "char_count": len(chunk.page_content),

            # Markdown hierarchy
            **chunk.metadata,


            "file_size": metadata["file_size"],
            "source_type": metadata["source_type"],
            "modified_time": metadata["modified_time"],
            "content_hash": metadata["content_hash"],
            "repo_version": metadata["repo_version"],
        }

        output.append(chunk_data)

    return output




def save_chunks(chunks: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(chunks)} chunks")
    print(f"Output: {output_path}")




if __name__ == "__main__":

    # Load Markdown metadata
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        md_metadata = json.load(f)



    output_dir = PROJECT_ROOT / config["output"]["directory"]
    output_path = output_dir / config["output"]["filename"]

    all_chunks = []

    for metadata in md_metadata:
        chunks = chunk_markdown(metadata)
        all_chunks.extend(chunks)

    save_chunks(all_chunks, output_path)


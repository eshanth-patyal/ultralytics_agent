from pathlib import Path
from collections import Counter

def count_file_extensions(directory):
    directory = Path(directory)

    extension_counts = Counter()

    for file in directory.rglob("*"):
        if file.is_file():
            extension = file.suffix.lower() or "[no extension]"
            extension_counts[extension] += 1

    print(f"Directory: {directory.resolve()}")
    print(f"Total files: {sum(extension_counts.values())}\n")

    print(f"{'Extension':<20} {'Count':>10}")
    print("-" * 32)

    for extension, count in extension_counts.most_common():
        print(f"{extension:<20} {count:>10}")


directory = "../ultralytics-8.4.7"

count_file_extensions(directory)
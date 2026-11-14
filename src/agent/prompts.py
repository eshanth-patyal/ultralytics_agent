SEARCH_GUIDE = """Each search tool takes a method:
- dense: similar wording and concepts
- bm25: exact names, such as functions, classes, arguments, and config keys
- hybrid: both, combined with equal weight

Use bm25 for a specific identifier, dense for a conceptual question, and hybrid when unsure.
Write a draft answer. Every concrete claim needs a citation with the file path and line range when the chunk has one.
If the chunks do not support the question, say what is missing.
"""

RESEARCH_GUIDE = """Rewrite the draft so every claim is supported by the new chunks.
Drop a claim the chunks do not support. Keep the file path and line range on each claim.
"""

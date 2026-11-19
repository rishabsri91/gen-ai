"""
chunking.py
===========
LangChain text chunking strategies — updated for langchain v0.2+

All splitters import from `langchain_text_splitters` (standalone package)
instead of the deprecated `langchain.text_splitter`.

Levels:
  1. Character Splitting     — fixed-size character chunks
  2. Word Splitting          — splits on whitespace boundaries
  3. Sentence Splitting      — splits on sentence-ending punctuation
  4. Recursive Splitting     — natural boundaries (paragraphs → sentences → words → chars)
  5. Markdown Splitting      — header/paragraph-aware
  6. Python Code Splitting   — class/def/function-aware

Each function demonstrates both with and without overlap.
Run: python chunking.py
     Comment/uncomment lines in main() to choose which strategies run.
"""

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    MarkdownTextSplitter,
    Language,
)

# ── Shared sample texts ───────────────────────────────────────────────────────

SHORT_TEXT = (
    "This is the text I would like to chunk up. "
    "It is the example text for this exercise."
)

LONG_TEXT = """
One of the most important things I didn't understand about the world when I was a child is the degree to which the returns for performance are superlinear.

Teachers and coaches implicitly told us the returns were linear. "You get out," I heard a thousand times, "what you put in." They meant well, but this is rarely true. If your product is only half as good as your competitor's, you don't get half as many customers. You get no customers, and you go out of business.

It's obviously true that the returns for performance are superlinear in business. Some think this is a flaw of capitalism, and that if we changed the rules it would stop being true. But superlinear returns for performance are a feature of the world, not an artifact of rules we've invented. We see the same pattern in fame, power, military victories, knowledge, and even benefit to humanity. In all of these, the rich get richer. [1]
"""

MARKDOWN_TEXT = """
# Fun in California

## Driving

Try driving on the 1 down to San Diego

### Food

Make sure to eat a burrito while you're there

## Hiking

Go to Yosemite
"""

PYTHON_TEXT = """
class Person:
  def __init__(self, name, age):
    self.name = name
    self.age = age

p1 = Person("John", 36)

for i in range(10):
    print(i)
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def header(title: str) -> None:
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)


def subheader(label: str) -> None:
    print(f"\n  ── {label}")


def print_chunks(chunks: list) -> None:
    for i, doc in enumerate(chunks):
        print(f"    [{i}] {repr(doc.page_content)}")


# ── Level 1: Character Splitting ──────────────────────────────────────────────

def character_splitting(text: str = SHORT_TEXT) -> None:
    """
    Splits text into fixed-size character chunks regardless of word or sentence
    boundaries. chunk_size is measured in characters.
    """
    header("LEVEL 1 — Character Splitting")
    print(f"  Text: {repr(text)}\n")

    # Without overlap
    subheader("No overlap  (chunk_size=35, overlap=0)")
    splitter = CharacterTextSplitter(
        chunk_size=35, chunk_overlap=0, separator="", strip_whitespace=False
    )
    print_chunks(splitter.create_documents([text]))

    # With overlap — trailing characters are repeated at the start of the next chunk
    subheader("With overlap  (chunk_size=35, overlap=10)")
    print("  overlap=10 → last 10 chars of each chunk appear at start of the next")
    splitter_ov = CharacterTextSplitter(
        chunk_size=35, chunk_overlap=10, separator="", strip_whitespace=False
    )
    print_chunks(splitter_ov.create_documents([text]))


# ── Level 2: Word Splitting ───────────────────────────────────────────────────

def word_splitting(text: str = LONG_TEXT) -> None:
    """
    Splits on whitespace (separator=" ") so chunks never break mid-word.
    chunk_size is still in characters; adjust to control approximate word count.
    A chunk_size of 50 chars ≈ 8–10 words at average English word length (~5 chars + space).
    """
    header("LEVEL 2 — Word Splitting")
    print("  separator=' '  → chunks always end at a word boundary\n")

    # Without overlap
    subheader("No overlap  (chunk_size=50, overlap=0)")
    splitter = CharacterTextSplitter(
        chunk_size=50, chunk_overlap=0, separator=" ", strip_whitespace=True
    )
    print_chunks(splitter.create_documents([text]))

    # With overlap — last N characters (partial words possible) repeat in next chunk
    subheader("With overlap  (chunk_size=50, overlap=15)")
    splitter_ov = CharacterTextSplitter(
        chunk_size=50, chunk_overlap=15, separator=" ", strip_whitespace=True
    )
    print_chunks(splitter_ov.create_documents([text]))


# ── Level 3: Sentence Splitting ───────────────────────────────────────────────

def sentence_splitting(text: str = LONG_TEXT) -> None:
    """
    Splits on sentence-ending punctuation ('. ', '? ', '! ') before falling back
    to newlines and spaces. This keeps complete sentences in each chunk.

    Uses RecursiveCharacterTextSplitter with custom sentence-aware separators —
    no external NLP library required.
    """
    header("LEVEL 3 — Sentence Splitting")
    print("  separators=['. ', '? ', '! ', '\\n', ' ']  → chunks end at sentence boundaries\n")

    sentence_separators = [". ", "? ", "! ", "\n\n", "\n", " ", ""]

    # Without overlap
    subheader("No overlap  (chunk_size=200, overlap=0)")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=0,
        separators=sentence_separators,
        keep_separator=True,
    )
    print_chunks(splitter.create_documents([text]))

    # With overlap — last N characters from previous chunk prepended to next
    subheader("With overlap  (chunk_size=200, overlap=50)")
    print("  overlap=50 → context from the end of the previous sentence carries over")
    splitter_ov = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=sentence_separators,
        keep_separator=True,
    )
    print_chunks(splitter_ov.create_documents([text]))


# ── Level 4: Recursive Character Splitting ────────────────────────────────────

def recursive_splitting(text: str = LONG_TEXT) -> None:
    """
    Tries separators in order: ['\\n\\n', '\\n', ' ', ''] — splits on the largest
    natural boundary that keeps chunks within chunk_size. Falls back to
    character-level only when necessary.
    """
    header("LEVEL 4 — Recursive Character Splitting")
    print("  Tries: ['\\n\\n', '\\n', ' ', '']  — preserves semantic structure\n")

    # Without overlap
    subheader("No overlap  (chunk_size=300, overlap=0)")
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    chunks = splitter.create_documents([text])
    print(f"    → {len(chunks)} chunks")
    print_chunks(chunks)

    # With overlap
    subheader("With overlap  (chunk_size=300, overlap=60)")
    splitter_ov = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=60)
    chunks_ov = splitter_ov.create_documents([text])
    print(f"    → {len(chunks_ov)} chunks  (more chunks due to overlap)")
    print_chunks(chunks_ov)


# ── Level 5: Markdown Splitting ───────────────────────────────────────────────

def markdown_splitting(text: str = MARKDOWN_TEXT) -> None:
    """
    Respects Markdown structure: splits on headers (#, ##, ###), then paragraphs,
    then sentences. Keeps heading context with its content.
    """
    header("LEVEL 5 — Markdown Splitting")
    print("  Splits on Markdown headers first, then paragraphs\n")

    # Without overlap
    subheader("No overlap  (chunk_size=60, overlap=0)")
    splitter = MarkdownTextSplitter(chunk_size=60, chunk_overlap=0)
    print_chunks(splitter.create_documents([text]))

    # With overlap
    subheader("With overlap  (chunk_size=60, overlap=15)")
    splitter_ov = MarkdownTextSplitter(chunk_size=60, chunk_overlap=15)
    print_chunks(splitter_ov.create_documents([text]))


# ── Level 6: Python Code Splitting ───────────────────────────────────────────

def python_code_splitting(text: str = PYTHON_TEXT) -> None:
    """
    Splits Python source code on class/def/function/decorator boundaries.
    Uses RecursiveCharacterTextSplitter.from_language(Language.PYTHON).

    Note: PythonCodeTextSplitter was removed in langchain-text-splitters v0.3+.
    """
    header("LEVEL 6 — Python Code Splitting")
    print("  from_language(Language.PYTHON) — splits on class/def boundaries\n")

    # Without overlap
    subheader("No overlap  (chunk_size=100, overlap=0)")
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=100, chunk_overlap=0
    )
    print_chunks(splitter.create_documents([text]))

    # With overlap
    subheader("With overlap  (chunk_size=100, overlap=20)")
    splitter_ov = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON, chunk_size=100, chunk_overlap=20
    )
    print_chunks(splitter_ov.create_documents([text]))


def main() -> None:
    character_splitting()       # Level 1 — fixed-size character chunks
    word_splitting()            # Level 2 — splits on whitespace boundaries
    sentence_splitting()        # Level 3 — splits on sentence-ending punctuation
    recursive_splitting()       # Level 4 — natural boundaries (paragraphs → sentences → words → chars)
    markdown_splitting()        # Level 5 — header/paragraph-aware
    python_code_splitting()     # Level 6 — class/def/function-aware


if __name__ == "__main__":
    main()

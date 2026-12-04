"""Find article spans on the same character offsets used by the stored body."""

from collections.abc import Iterator
import re
from unicodedata import category


_PARAGRAPH_BREAK = re.compile(r"\n(?:[^\S\n]*\n)+")
_SENTENCE_END = re.compile(r"""[.!?]+["'”’»)\]}]*(?=\s|$)""")
_TITLE_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs)\.$", re.IGNORECASE)
_DOTTED_ABBREVIATION = re.compile(r"\b(?:[a-z]\.){2,}$", re.IGNORECASE)
_SENTENCE_OPENING = re.compile(
    r'''\s+["“‘(]*(?:I|We|You|He|She|It|They|The|An?|This|That|These|Those|'''
    r"Then|Next|However|Meanwhile|When|After|Before|Because)\b"
)
_WORD = re.compile(r"[^\W_]+(?:['’.-][^\W_]+)*")
_RETRY_WORD = re.compile(r"[^\W_]+(?:(?:['’‐‑-]|(?<=\d)[.．](?=\d))[^\W_]+)*")


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    part = text[start:end]
    start += len(part) - len(part.lstrip())
    return start, start + len(part.strip())


def _paragraphs(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for separator in _PARAGRAPH_BREAK.finditer(text):
        yield _trimmed(text, start, separator.start())
        start = separator.end()
    yield _trimmed(text, start, len(text))


def _sentences(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    for punctuation in _SENTENCE_END.finditer(text, start, end):
        stop = punctuation.end()
        if punctuation[0] == ".":
            if _TITLE_ABBREVIATION.search(text, start, stop):
                continue
            if _DOTTED_ABBREVIATION.search(text, start, stop) and not _SENTENCE_OPENING.match(text, stop, end):
                continue
        yield _trimmed(text, start, stop)
        start = stop
    yield _trimmed(text, start, end)


def article_segments(text: str) -> Iterator[tuple[str, int, int]]:
    for paragraph_start, paragraph_end in _paragraphs(text):
        if paragraph_start == paragraph_end:
            continue
        yield "paragraph", paragraph_start, paragraph_end
        for sentence_start, sentence_end in _sentences(text, paragraph_start, paragraph_end):
            if sentence_start == sentence_end:
                continue
            yield "sentence", sentence_start, sentence_end
            for word in _WORD.finditer(text, sentence_start, sentence_end):
                yield "word", word.start(), word.end()


def _opens_retry_segment(text: str, position: int, end: int) -> bool:
    char = text[position]
    return (category(char) in {"Ps", "Pi"}
            or (char in "\"'" and position + 1 < end and text[position + 1].isalnum()))


def retry_segment_spans(text: str) -> Iterator[tuple[int, int]]:
    """Split reading targets at punctuation outside a word, keeping the original offsets."""
    for start, end in _paragraphs(text):
        position = start
        has_word = False
        while position < end:
            word = _RETRY_WORD.match(text, position, end)
            if word:
                has_word = True
                position = word.end()
            elif _opens_retry_segment(text, position, end):
                if has_word:
                    yield _trimmed(text, start, position)
                    start = position
                    has_word = False
                position += 1
            elif category(text[position]).startswith("P"):
                position += 1
                while (position < end and category(text[position]).startswith("P")
                       and not _opens_retry_segment(text, position, end)):
                    position += 1
                if has_word:
                    yield _trimmed(text, start, position)
                start = position
                has_word = False
            else:
                position += 1
        if has_word:
            yield _trimmed(text, start, end)

"""Splits long text into Discord messages without breaking formatting."""

import re
import unicodedata
from typing import NamedTuple, Optional

# Never split inside these
ATOMIC = re.compile(
    r"<a?:\w+:\d+>"                                 # Custom emoji
    r"|<(?:@[!&]?|#)\d+>"                           # User, role or channel mention
    r"|<t:-?\d+(?::[tTdDfFR])?>"                    # Timestamp
    r"|</[^<>\n]+:\d+>"                             # Slash command
    r"|\[[^\[\]\n]*\]\(<?https?://[^\s)>]+>?\)"     # Masked link
    r"|<https?://[^\s>]+>"                          # Link without embed
    r"|https?://[^\s<>]+"                           # Link
)
CODE_BLOCK_START = re.compile(r"```([\w+#.-]*)")

# Longest first, so "**" isn't read as two "*"
INLINE_MARKERS = ("**", "__", "~~", "||", "*", "_")

# Where to split, best first
PARAGRAPH, LINE, SENTENCE, SPACE, ANYWHERE = range(5)

# A split is only taken if it keeps at least this much of the message, otherwise a worse kind of split is tried
MIN_FILL = 0.5


class Format(NamedTuple):
    """Formatting that is open at some point in the text."""
    code_lang: Optional[str] # Language of the open code block ("" if none given), None outside code blocks
    markers: tuple[str, ...] # Open inline markers, including "`" for inline code
    block_quote: bool # Inside a ">>>" quote, which lasts until the end of the message

    def closing(self) -> str:
        return ("\n```" if self.code_lang is not None else "") + "".join(reversed(self.markers))

    def opening(self) -> str:
        return (">>> " if self.block_quote else "") + "".join(self.markers) + (f"```{self.code_lang}\n" if self.code_lang is not None else "")


class Split(NamedTuple):
    end: int # The part ends before this index
    resume: int # The next part starts at this index
    kind: int
    format: Format


def split_message(text: str, limit: int = 2000) -> list[str]:
    parts = []
    carry = "" # Formatting reopened at the start of the next part
    text = text.strip()

    while text:
        s = carry + text
        if len(s) <= limit:
            parts.append(s)
            break

        split = _choose_split(_find_splits(s, limit, start=len(carry)), limit)
        if split is None: # Nothing fits, e.g. a link longer than the limit
            split = Split(limit, limit, ANYWHERE, Format(None, (), False))

        part = s[:split.end].rstrip() + split.format.closing()
        if part.strip():
            parts.append(part)
        carry = split.format.opening()
        rest = s[split.resume:]
        # Keep indentation inside code blocks
        text = rest.lstrip("\n") if split.format.code_lang is not None else rest.lstrip()

    return parts


def _choose_split(splits: list[Split], limit: int) -> Optional[Split]:
    fitting = [split for split in splits if split.end + len(split.format.closing()) <= limit]
    for kind in (PARAGRAPH, LINE, SENTENCE, SPACE, ANYWHERE):
        good = [split for split in fitting if split.kind == kind and split.end >= limit * MIN_FILL]
        if good:
            return max(good, key=lambda split: split.end)
    return max(fitting, key=lambda split: split.end, default=None)


def _find_splits(s: str, limit: int, start: int) -> list[Split]:
    """All places in s[:limit] where it could be split, with the formatting open at each."""
    splits = []
    code_lang = None
    markers: list[str] = []
    block_quote = False
    line_start = True
    i = 0

    while i < min(len(s), limit):
        if i > start:
            kind = _split_kind(s, i, in_code=code_lang is not None or "`" in markers or "``" in markers)
            if kind is not None:
                resume = i + 2 if kind == PARAGRAPH else i + 1 if kind != ANYWHERE else i
                splits.append(Split(i, resume, kind, Format(code_lang, tuple(markers), block_quote)))

        char = s[i]

        if code_lang is not None: # Inside a code block nothing else is formatting
            if s.startswith("```", i):
                code_lang = None
                i += 3
            else:
                i += 1
            line_start = char == "\n"
            continue

        if markers and markers[-1] in ("`", "``"): # Same inside inline code
            if s.startswith(markers[-1], i):
                i += len(markers.pop())
            else:
                i += 1
            line_start = char == "\n"
            continue

        line_start, was_line_start = char == "\n", line_start

        if char == "\\": # Escaped character
            i += 2
        elif s.startswith("```", i):
            lang = CODE_BLOCK_START.match(s, i).group(1)
            code_lang = lang if s.startswith("\n", i + 3 + len(lang)) else ""
            i += 3 + len(code_lang)
        elif was_line_start and s.startswith(">>> ", i):
            block_quote = True
            i += 4
        elif match := ATOMIC.match(s, i):
            i = match.end()
        elif char == "`":
            ticks = "``" if s.startswith("``", i) else "`"
            if s.find(ticks, i + len(ticks)) != -1: # Like Discord, only formatting if it gets closed
                markers.append(ticks)
            i += len(ticks)
        elif marker := next((m for m in INLINE_MARKERS if s.startswith(m, i)), None):
            # Discord's rules: "*" and "_" need text right inside them, the double markers don't
            before = s[i - 1] if i > 0 else " "
            after = s[i + len(marker)] if i + len(marker) < len(s) else " "
            can_open = can_close = True
            if marker in ("*", "_"):
                can_open, can_close = not after.isspace(), not before.isspace()
            if marker == "_": # Underscores inside words (snake_case) aren't italics
                can_open, can_close = can_open and not before.isalnum(), can_close and not after.isalnum()
            if marker in markers and can_close:
                del markers[len(markers) - 1 - markers[::-1].index(marker)]
            elif can_open and s.find(marker, i + len(marker)) != -1:
                markers.append(marker)
            i += len(marker)
        else:
            i += 1

    return splits


def _split_kind(s: str, i: int, in_code: bool) -> Optional[int]:
    """How good splitting s before index i is, or None if it would break a character."""
    char, prev = s[i], s[i - 1]
    if s.startswith("\n\n", i) and not in_code:
        return PARAGRAPH
    if char == "\n":
        return LINE
    if char == " " and prev in ".!?:;":
        return SENTENCE
    if char.isspace():
        return SPACE
    if _breaks_character(prev, char):
        return None
    return ANYWHERE


def _breaks_character(prev: str, char: str) -> bool:
    """Whether splitting between prev and char would break an emoji or accented character."""
    code = ord(char)
    return (
        "\u200d" in (prev, char) # Zero width joiner (👨‍👩‍👧)
        or char in "\ufe0e\ufe0f" # Variation selectors
        or 0x1F3FB <= code <= 0x1F3FF # Skin tones
        or 0xE0020 <= code <= 0xE007F # Flag tags
        or unicodedata.category(char) in ("Mn", "Mc", "Me") # Combining marks
        or (0x1F1E6 <= ord(prev) <= 0x1F1FF and 0x1F1E6 <= code <= 0x1F1FF) # Flags (pairs of regional indicators)
    )

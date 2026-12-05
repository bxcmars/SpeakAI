"""Copy all English MFA pronunciations for the words in a single transcript."""

import argparse
from pathlib import Path
import re


def transcript_words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    words = set(transcript_words(args.transcript.read_text(encoding="utf-8")))
    if not words:
        raise ValueError("The transcript contains no English words")

    entries = []
    covered = set()
    with args.dictionary.open(encoding="utf-8", newline="") as source:
        for line in source:
            fields = line.split(maxsplit=1)
            if fields and fields[0] in words:
                entries.append(line)
                covered.add(fields[0])
    if missing := words - covered:
        raise ValueError(f"Words missing from the dictionary: {', '.join(sorted(missing))}")

    with args.output.open("x", encoding="utf-8", newline="") as target:
        target.writelines(entries)
    print(f"Saved {len(entries)} pronunciations for {len(covered)} words to {args.output}")


if __name__ == "__main__":
    main()

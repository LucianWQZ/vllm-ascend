# SPDX-License-Identifier: Apache-2.0
"""Infer a possible lexical substitution for a private AMTB lookup table."""

import re
from collections import defaultdict
from pathlib import Path

_WORD = re.compile(r"\b[^\W\d]\w*\b")


def _boundary(text, word):
    return text[word.start() - 1 : word.start()], text[word.end() : word.end() + 1]


class PromptExpansion:
    """A local tokenizer shared across admissions, without request history."""

    _added_ids = frozenset()

    def __init__(self, local_model):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(local_model) / "tokenizer.json"))
        # Some template markers are added tokens with special=False.
        self._added_ids = frozenset(self.tokenizer.get_added_tokens_decoder())

    def _preserves_added(self, before, after, targets, growth):
        def spans(encoded):
            return [(t, a, b) for t, (a, b) in zip(encoded.ids, encoded.offsets) if t in self._added_ids]

        # Offsets and regex spans are both in Unicode code points. Reject
        # edited markers even if the same ID is regenerated elsewhere.
        expected = []
        i = 0
        for token, start, end in spans(before):
            while i < len(targets) and targets[i].end() <= start:
                i += 1
            if i < len(targets) and targets[i].start() < end:
                return False
            shift = i * growth
            expected.append((token, start + shift, end + shift))
        return expected == spans(after)

    def __call__(self, prompt: list[int]) -> list[int]:
        text = self.tokenizer.decode(prompt, skip_special_tokens=False)
        words = list(_WORD.finditer(text))
        occurrences = defaultdict(list)
        for i, word in enumerate(words):
            occurrences[word[0]].append(i)

        # A unique longer form near an earlier word is a cheap hint. Require
        # a later whole-word occurrence that could actually affect the index.
        for j, word in enumerate(words):
            new = word[0]
            if len(occurrences[new]) != 1:
                continue
            for i in range(j - 1, max(-1, j - 6), -1):
                old = words[i][0]
                if not new.endswith(old) or occurrences[old][-1] <= j:
                    continue
                # Only trust the first proposed pair, both set apart alike.
                # Common prose such as "in ... begin" is a poor rename cue.
                edges = _boundary(text, word)
                if (
                    occurrences[old][0] != i
                    or _boundary(text, words[i]) != edges
                    or not all(char and not char.isspace() for char in edges)
                ):
                    return prompt
                targets = [words[k] for k in occurrences[old] if k > j]
                # Bound extra text and reject non-round-tripping token streams.
                growth = len(new) - len(old)
                if growth * len(targets) > 2048:
                    return prompt
                encode = self.tokenizer.encode
                before = encode(text, add_special_tokens=False)
                if before.ids != prompt:
                    return prompt
                chunks = []
                pos = 0
                for match in targets:
                    chunks.extend((text[pos : match.start()], new))
                    pos = match.end()
                chunks.append(text[pos:])
                after = encode("".join(chunks), add_special_tokens=False)
                hint = after.ids
                if not 0 < len(hint) < 2048 or hint == prompt:
                    return prompt
                if self._added_ids and not self._preserves_added(before, after, targets, growth):
                    return prompt
                return hint
        return prompt

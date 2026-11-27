"""Request-conditioned vocabulary selection for the DSpark Q8 draft head."""

from collections import Counter
from copy import copy
import json
from pathlib import Path

import torch


class DraftVocabulary:
    def __init__(self, path, vocab, limit):
        profile = json.loads(Path(path).read_text())
        if profile["vocab"] != vocab or not 0 < limit <= vocab:
            raise ValueError("DSpark vocabulary profile does not match the checkpoint")
        self.vocab, self.limit = vocab, limit
        self.specials = tuple(dict.fromkeys(profile["specials"]))
        self.ranked = tuple(dict.fromkeys(profile["ranked"]))
        if len(self.specials) > limit or any(type(i) is not int or not 0 <= i < vocab for i in (*self.specials, *self.ranked)):
            raise ValueError("Invalid DSpark vocabulary profile tokens")

    def select(self, tokens):
        context = Counter(token for token in tokens if 0 <= token < self.vocab)
        ids = dict.fromkeys(self.specials)
        ids.update(dict.fromkeys(i for i in tokens[-2048:] if i in context))
        ids.update(dict.fromkeys(i for i, _ in context.most_common(self.limit // 5)))
        for token in self.ranked:
            if len(ids) >= self.limit:
                break
            ids[token] = None
        for token in range(self.vocab):
            if len(ids) >= self.limit:
                break
            ids[token] = None
        return tuple(sorted(tuple(ids)[:self.limit]))


class DraftHeadProjection:
    def __init__(self, head, ids):
        self.head = copy(head)
        self.ids = torch.tensor(ids, dtype=torch.int64, device=head.q.device)
        self.head.q = head.q.index_select(1, self.ids)
        self.head.s = head.s.index_select(1, self.ids)
        self.head.N = len(ids)
        self.head.w = self.head.w8a8 = None
        self.head._align = {}

    def refresh(self, head, ids):
        # Captured XPU graphs keep the pointers to these buffers. Refresh the
        # contents for a new prompt without allocating another projection.
        self.ids.copy_(torch.tensor(ids, dtype=torch.int64, device=self.ids.device))
        torch.index_select(head.q, 1, self.ids, out=self.head.q)
        torch.index_select(head.s, 1, self.ids, out=self.head.s)

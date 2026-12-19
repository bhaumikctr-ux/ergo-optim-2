# SPDX-License-Identifier: Apache-2.0
"""Zero-Parameter Suffix-Automaton Speculative Proposer for Amazon Ergo Coding Agents.

Exploits the massive substring repetition in agentic coding traces (file edits,
diffs, tool calls, JSON schemas, stack traces over 100K-381K prompts) with:
  * ZERO extra HBM (no draft model weights competing with Ergo's 1.1T experts).
  * ZERO device draft forward pass (O(1) amortized state extension & O(m+K)
    drafting on the host's 192 Xeon Sapphire Rapids vCPUs).
  * Exact losslessness when verified through Ergo's existing multi-token DCP+SWA
    verification path (``S = 1 + K``) and ``probabilistic_rejection_sampler``.

Data structure: Online Suffix Automaton (SAM) per request plus an optional
bounded global/workspace SAM capturing recurring boilerplate across sessions.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class _SAMState:
    length: int = 0
    link: int = -1
    next: dict[int, int] = field(default_factory=dict)
    endpos: int = -1  # most recent occurrence index in the indexed token buffer
    freq: int = 0     # occurrence count for confidence scoring


class SuffixAutomaton:
    """Online O(n) Suffix Automaton over integer token IDs with endpos tracking."""

    def __init__(self, max_tokens: int = 524288) -> None:
        self.max_tokens = max_tokens
        self.tokens: list[int] = []
        self.states: list[_SAMState] = [_SAMState(length=0, link=-1)]
        self.last: int = 0

    def reset(self) -> None:
        self.tokens.clear()
        self.states = [_SAMState(length=0, link=-1)]
        self.last = 0

    def extend_token(self, tok: int) -> None:
        if len(self.tokens) >= self.max_tokens:
            return
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.states)
        self.states.append(_SAMState(length=self.states[self.last].length + 1, endpos=pos, freq=1))
        p = self.last
        while p != -1 and tok not in self.states[p].next:
            self.states[p].next[tok] = cur
            p = self.states[p].link
        if p == -1:
            self.states[cur].link = 0
        else:
            q = self.states[p].next[tok]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = len(self.states)
                qs = self.states[q]
                self.states.append(
                    _SAMState(
                        length=self.states[p].length + 1,
                        link=qs.link,
                        next=dict(qs.next),
                        endpos=qs.endpos,
                        freq=qs.freq,
                    )
                )
                while p != -1 and self.states[p].next.get(tok) == q:
                    self.states[p].next[tok] = clone
                    p = self.states[p].link
                qs.link = clone
                self.states[cur].link = clone

        # Propagate latest endpos & frequency up a bounded suffix-link chain so
        # recent matches are found immediately without full offline topo-sort.
        u = self.states[cur].link
        hops = 0
        while u > 0 and hops < 16:
            st = self.states[u]
            st.endpos = pos
            st.freq += 1
            u = st.link
            hops += 1
        self.last = cur

    def extend_tokens(self, toks: list[int]) -> None:
        for t in toks:
            self.extend_token(int(t))

    def propose(
        self,
        context_tail: list[int],
        num_spec_tokens: int,
        min_match_len: int = 3,
        max_match_len: int = 32,
        exclude_latest_endpos: bool = True,
    ) -> tuple[list[int], int]:
        """Find the longest matching suffix of ``context_tail`` that has at
        least one continuation token, and return ``(draft_tokens, match_len)``."""
        if num_spec_tokens <= 0 or not context_tail or len(self.tokens) < min_match_len + 1:
            return [], 0

        tail = context_tail[-max_match_len:]
        n_tail = len(tail)
        buf_len = len(self.tokens)
        latest_idx = buf_len - 1

        # Search longest suffix of `tail` matching inside SAM with a valid continuation
        for start in range(0, max(0, n_tail - min_match_len + 1)):
            match_len = n_tail - start
            st_idx = 0
            matched = True
            for tok in tail[start:]:
                nxt = self.states[st_idx].next.get(tok)
                if nxt is None:
                    matched = False
                    break
                st_idx = nxt
            if not matched:
                continue

            ep = self.states[st_idx].endpos
            # If the only known occurrence is the very end of the request itself,
            # there is no continuation after it yet; step to suffix link or skip.
            if exclude_latest_endpos and ep == latest_idx:
                # Try one fallback via an earlier match in the buffer if available
                ep = self._find_earlier_endpos(tail[start:], latest_idx)
            if ep < 0 or ep + 1 >= buf_len:
                continue

            end = min(buf_len, ep + 1 + num_spec_tokens)
            return self.tokens[ep + 1 : end], match_len

        return [], 0

    def _find_earlier_endpos(self, pattern: list[int], latest_idx: int) -> int:
        """Scan backwards in a bounded recent window for an earlier occurrence
        of ``pattern`` strictly before ``latest_idx``."""
        m = len(pattern)
        if m == 0 or latest_idx < m:
            return -1
        # Search last 65,536 tokens (covers the active coding context & recent turns)
        lo = max(m - 1, latest_idx - 65536)
        last_tok = pattern[-1]
        for end_i in range(latest_idx - 1, lo - 1, -1):
            if self.tokens[end_i] == last_tok and self.tokens[end_i - m + 1 : end_i + 1] == pattern:
                return end_i
        return -1


class ErgoSuffixProposer:
    """Per-request + shared-workspace zero-parameter speculative proposer.

    Designed for direct integration with vLLM Neuron's decode loop & multi-token
    DCP/SWA verification path without allocating any device memory.
    """

    def __init__(
        self,
        num_spec_tokens: int = 5,
        min_match_len: int = 3,
        max_match_len: int = 32,
        max_cached_requests: int = 128,
        enable_global_corpus: bool = True,
        global_corpus_max_tokens: int = 262144,
    ) -> None:
        if num_spec_tokens < 1:
            raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens}")
        if min_match_len < 1:
            raise ValueError(f"min_match_len must be >= 1, got {min_match_len}")
        self.num_spec_tokens = num_spec_tokens
        self.min_match_len = min_match_len
        self.max_match_len = max_match_len
        self.max_cached_requests = max_cached_requests
        self._req_sams: OrderedDict[str, SuffixAutomaton] = OrderedDict()
        self._global_sam = (
            SuffixAutomaton(max_tokens=global_corpus_max_tokens)
            if enable_global_corpus
            else None
        )

    def register_prompt(self, request_id: str, prompt_token_ids: list[int]) -> None:
        sam = SuffixAutomaton()
        sam.extend_tokens(prompt_token_ids)
        self._req_sams[request_id] = sam
        self._req_sams.move_to_end(request_id)
        while len(self._req_sams) > self.max_cached_requests:
            self._req_sams.popitem(last=False)

    def update_accepted_tokens(self, request_id: str, new_tokens: list[int]) -> None:
        sam = self._req_sams.get(request_id)
        if sam is not None:
            sam.extend_tokens(new_tokens)
            self._req_sams.move_to_end(request_id)
        if self._global_sam is not None:
            self._global_sam.extend_tokens(new_tokens)

    def remove_request(self, request_id: str) -> None:
        self._req_sams.pop(request_id, None)

    def propose(self, request_id: str, context_tail: list[int] | None = None) -> list[int]:
        """Propose up to ``num_spec_tokens`` lossless candidate tokens for ``request_id``.

        Checks the request's own prompt/output SAM first (highest relevance for
        code edits and tool outputs), then falls back to the shared workspace SAM.
        """
        sam = self._req_sams.get(request_id)
        tail = context_tail
        if tail is None and sam is not None:
            tail = sam.tokens[-self.max_match_len :]
        if not tail:
            return []

        if sam is not None:
            draft, mlen = sam.propose(
                tail,
                self.num_spec_tokens,
                min_match_len=self.min_match_len,
                max_match_len=self.max_match_len,
                exclude_latest_endpos=True,
            )
            if draft:
                return draft

        if self._global_sam is not None:
            draft, _ = self._global_sam.propose(
                tail,
                self.num_spec_tokens,
                min_match_len=self.min_match_len,
                max_match_len=self.max_match_len,
                exclude_latest_endpos=False,
            )
            if draft:
                return draft

        return []

    def propose_batch(
        self, request_ids: list[str], pad_token_id: int = 0
    ) -> tuple[list[list[int]], list[int]]:
        """Propose fixed-width padded draft rows ``[B, K]`` plus valid lengths ``[B]``."""
        drafts: list[list[int]] = []
        lengths: list[int] = []
        for rid in request_ids:
            d = self.propose(rid)
            lengths.append(len(d))
            if len(d) < self.num_spec_tokens:
                d = d + [pad_token_id] * (self.num_spec_tokens - len(d))
            drafts.append(d[: self.num_spec_tokens])
        return drafts, lengths

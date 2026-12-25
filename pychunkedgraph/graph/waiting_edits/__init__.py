"""
Edits that wait: one that another keeps from its objects waits for its turn, and merges
that wait for objects that link up are made as one edit, a combined operation.

`README.md` tells people how it works; `CLAUDE.md` what a change here must keep.
"""

from .waiting import execute

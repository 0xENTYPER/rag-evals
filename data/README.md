# Data

`peps/` holds 60 Python Enhancement Proposals, copied unchanged from
[python/peps](https://github.com/python/peps). Each file states its own terms at the end: public domain, or
CC0-1.0-Universal for the newer ones.

`questions.jsonl` holds 79 questions written for this repository. Each has the document that answers it and a
short piece of evidence text copied from that document. A chunk counts as correct when it belongs to that
document and contains the evidence. The questions are worded the way a person would ask, not the way the
document phrases the answer, so matching on shared words alone is not enough.

# Morpheme Tokenization for LLMs

Max van der Veen, Harsh Sharma, Vincent Roberson

Can a language model learn from the connection between `try` and `tried`?
We compared **Morphizer**, which splits `tried` into `try` and `ed`, with
**byte-pair encoding (BPE)**, which learns frequent character sequences.
We trained two small Transformers on TinyStories with 11,823 tokens in each vocabulary.

The models scored nearly the same on TinyStories (0.804 vs. 0.798 bits per
character). On WikiText-103, Morphizer scored lower but produced more unknown
tokens, so its advantage remains uncertain.

## Google Docs

- [Research paper](https://docs.google.com/document/d/1GvCyPqZn9PW4caK7b8VMIWhq7paZGngL4Q_xMAAgLRA)
- [Setup and training](https://docs.google.com/document/d/1DOXu3ali7fRldJWHHDFsLjHbpFXvUXW8UFTn1_fC7Nc)
- [Tokenizers and model design](https://docs.google.com/document/d/1CEpYn-qJmXJTfU6r-GYiMzIB9aafc5tMAYZvgIR01b8)
- [Evaluation and results](https://docs.google.com/document/d/12Z34LshmIFJec_e881YRK9NQZRH1icALM03gLWiEMWQ)
- [Research guide](https://docs.google.com/document/d/1W4r0V3ixWxbeEsNTHElD6q1WGSMrPAousSq_X0g6Q0U) — worked examples, vocabulary analysis, training logs and follow-up experiments

Originally submitted as a CSCI 682 class assignment on December 13, 2026.

The code, trained models and results use the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for data licenses and attribution.

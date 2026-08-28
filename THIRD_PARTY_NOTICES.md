# Third-party notices

The repository contains the CANVAS algorithm and a thin model adapter. It does
not vendor the following dependencies or redistribute their checkpoints,
datasets, renderer weights, or source trees. Obtain and use each component
under the terms supplied by its upstream authors.

* **vHector** — the adapter expects a compatible upstream tokenizer and SVG
  conversion module supplied through `VHECTOR_CODE` or `--upstream-code`.
  Upstream source: <https://github.com/LeonardoZini/vHector>. Check the
  upstream repository's current licensing terms before redistributing its
  source or checkpoint; this repository vendors neither.
* **vLLM** — optional batched inference engine:
  <https://github.com/vllm-project/vllm>.
* **Transformers** — optional tokenizer/model-loading dependency:
  <https://github.com/huggingface/transformers>.

Any renderer, CLIP/HPS model, benchmark reference asset, or scorer used with
the external reward-worker protocol is a separate component. Its license,
model-card terms, and dataset terms remain the responsibility of the user who
supplies it. The root `LICENSE` applies only to original CANVAS code in this
repository; it does not relicense third-party material.

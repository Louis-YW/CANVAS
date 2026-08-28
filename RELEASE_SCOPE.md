# Release scope

This branch is a source-only release of the main CANVAS method.

## Included

* parser-first-hit, stroke-wise H1 sampling and its probability core;
* the no-ground-truth SVG grammar processor used during decoding;
* a path-configurable vHector adapter (interface only, no upstream checkout);
* batched/resumable runner code;
* unit tests for the model-independent core, grammar state machine, and worker
  protocol;
* placeholder configuration, documentation, and third-party notices.

## Deliberately excluded

* all experiment outputs: SVG/PNG generations, metrics, tables, and logs;
* all datasets, prompts, reference files, and benchmark manifests except the
  one-line schema example;
* model checkpoints, tokenizer files, renderer weights, and caches;
* benchmark-specific evaluators and private reward workers;
* H2/H3/HEOS, token-wise/fixed-block, MCMC, baseline, and other ablation
  implementations;
* internal launchers, audit scripts, and machine-specific paths.

The local provenance scratch copy used while assembling this branch is kept
outside `CANVAS_release` and is not part of the Git release.

# External reward-worker protocol

The H1 runner launches the renderer and semantic reward in a separate process
so model decoding, rendering, and scoring remain independently replaceable.
The worker communicates over UTF-8 JSON-lines on standard input/output;
diagnostic text belongs on standard error.

The worker must derive scores only from the request's caption and candidate
SVG. It must not use request identifiers to look up sample-specific references,
ground-truth assets, labels, or cached benchmark scores.

## Startup

The worker must print one line beginning with:

```text
STRICT_AAA_REWARD_READY\t
```

The suffix is a JSON object containing at least `{"ready": true}`. It may
also report a worker name and scorer identifier, for example:

```json
{"ready":true,"scorer_id":"my-render-reward","worker":"local"}
```

## Score request

Each request is one JSON object on standard input:

```json
{
  "op": "score",
  "request_id": "request-00000000",
  "caption": "a simple red square",
  "items": [
    {
      "candidate_index": 0,
      "output_id": "candidate-0",
      "svg_path": "/temporary/request/candidate-0.svg"
    }
  ]
}
```

The worker must answer with one line beginning with
`STRICT_AAA_REWARD_RESPONSE\t`. The JSON suffix must contain the same
`request_id` and one response row per input item. Every row must include:

```json
{
  "candidate_index": 0,
  "output_id": "candidate-0",
  "render_ok": true,
  "bounded_score": 0.73
}
```

`bounded_score` must be finite and in `[0, 1]`. For a renderer or scorer
failure, return `render_ok: false`, a human-readable `render_error`, and any
finite diagnostic fields that are useful; the runner assigns its positive
failure mass to that outcome. Additional fields are preserved in the run
receipt.

## Shutdown

The runner sends:

```json
{"op":"shutdown","request_id":"shutdown"}
```

The worker should flush and exit cleanly. It should never print credentials,
model paths containing secrets, or binary data to standard output.

The repository includes the protocol constants and score validator in
`canvas.rewards.protocol`. Applications provide their own renderer and scoring
implementation.

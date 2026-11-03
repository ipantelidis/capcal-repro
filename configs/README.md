# Configs

Experiment definitions in YAML, consumed by the CLIs in `reproduction.experiments`.

```
configs/
├── models/        one file per checkpoint: HF repo id, pinned revision, dtype, max length
├── methods/       one file per reranking method / variant (baseline, CapCal fixed, CapCal adaptive, PSC, ...)
└── experiments/   compositions of models x datasets x methods that correspond to a table or figure
```

A config never contains paths; locations are resolved from the environment by
`reproduction.paths`. Every run stores the fully resolved config in its `manifest.json`.

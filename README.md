# AlgoGen — Extended Repository

This repository preserves the original AlgoGen implementation and adds separate modules for DP generation and algorithm visualization.

## Structure

```text
.
├── run_pipeline.py
├── renderer/                 # Previous rendering pipeline
├── eval/                     # Previous evaluation code
├── toolmaker/                # Previous tool-making component
├── prompt/                   # Previous prompts/specifications
├── example/                  # Previous input examples
├── outputs/                  # Existing generated outputs
├── video/                    # Existing rendered videos
├── engine/
│   └── dpgen/                # NEW: DP generation engine
└── algoviz/                  # NEW: algorithm visualization package
```

## Previous work — preserved

The existing root pipeline, renderer, evaluation modules, toolmaker, prompt assets, examples, outputs, and videos remain in their original locations. They have not been moved or replaced.

## New additions

- **`engine/dpgen/`** — analysis, cataloguing, C++ code generation, DP tracing, explanations, PDF references, pipeline orchestration, repair, execution, sandboxing, and VTA support.
- **`algoviz/`** — visualization library, expression utilities, pipeline integration, engine-path handling, storyboards, tracing, primitives, instrumentation, scenes, rendering, textbook support, and CLI entry point.

## Quick start — existing pipeline

```bash
conda create -n algogen python=3.10
conda activate algogen
python -m pip install -r requirements.txt
python run_pipeline.py
```

The existing pipeline may require a SiliconFlow API key and Manim system dependencies. Supply credentials through environment variables; never commit real keys. Example:

```bash
export SILICONFLOW_API_KEY="YOUR_API_KEY"
```

## Extension notes

The new packages are kept separate to make the boundary between previous work and new work clear. Adding these modules does not automatically wire every new workflow into `run_pipeline.py`; verify each module's dependencies and integration points before running it.

## Privacy hygiene

Personal contact details and secret-like values in the uploaded source were replaced with generic placeholders where detected. Keep personal emails, access tokens, passwords, private keys, and machine-specific paths out of public commits.

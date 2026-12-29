"""Dev-time prompt optimization with DSPy (Stage 8, PLAN 12.1).

Never imported by the app: the runtime reads plain prompt files from `core/prompts/`. DSPy
comes from the `optimize` extra, which is never in the Docker image. Every model call goes to
the local Ollama only.
"""

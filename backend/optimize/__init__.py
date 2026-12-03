"""Dev-time prompt optimization with DSPy (Stage 8, PLAN 12.1).

Never imported by the app: the runtime reads plain prompt files from `core/prompts/`. DSPy
comes from the `optimize` extra, which `install.sh` never installs. Every model call goes to
the local Ollama only.
"""

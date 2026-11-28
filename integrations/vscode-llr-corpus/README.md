# LLR Tier-2 Corpus Companion (VS Code / Cursor Extension)

Automatically streams active workspace source files on save to your local LLR-enabled inference server (`/v1/llr/corpus`) so LLR's persistent **Tier-2 `CorpusSuffixIndex`** immediately hits **Zero-Draft Fast-Path** during code editing, refactoring, and AI agent loops — with **0% quality loss (100% mathematically lossless)**.

## Install Locally

```bash
cd integrations/vscode-llr-corpus
# Open directly in VS Code / Cursor Extension Development Host (F5), or package with vsce:
npx @vscode/vsce package
code --install-extension llr-corpus-companion-0.1.0.vsix
```

## Offline Pre-Warm CLI Alternative

For headless / Basalt / vLLM deployments without an IDE, pre-index any repository in milliseconds using:

```bash
llr-index-repo /path/to/your/repo --tokenizer Qwen/Qwen3-8B --out .llr_corpus.json --basalt-out .llr_corpus.basalt
```

# Security Policy

## Reporting a vulnerability

If you discover a security issue in TullTaxa AI, please do **not** open a
public GitHub issue. Instead, report it privately by emailing the
maintainer at the address listed in `pyproject.toml`.

Please include:

- A description of the issue and its potential impact.
- Steps to reproduce, or a proof-of-concept.
- Any suggested mitigation.

You can expect an initial acknowledgement within a few days.

## Handling of secrets

This project never reads credentials from source files. All secrets
are loaded from environment variables (typically via a local `.env`
file, or the deployment platform's environment UI):

| Variable             | Purpose                                                   |
|----------------------|-----------------------------------------------------------|
| `ANTHROPIC_API_KEY`  | Claude API access                                         |
| `VOYAGE_API_KEY`     | Voyage AI embeddings (optional — RAG degrades gracefully) |
| `MONGO_URI`          | MongoDB Atlas connection (optional — logging + RAG)       |

The `.env` file is listed in `.gitignore`. A template with empty
values is provided as `.env.example`.

If you accidentally commit a secret, rotate it immediately at the
provider, then remove it from history with `git filter-repo` or BFG
Repo-Cleaner before pushing.

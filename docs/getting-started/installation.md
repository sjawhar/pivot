# Installation

## Requirements

- **Python 3.13+** (3.14+ for experimental InterpreterPoolExecutor)
- **Unix only** (Linux/macOS)

## Installing from PyPI

```bash
uv add pivot
```

Pivot decides whether a stage's result still holds with `incremental-python`, a package in Rust
that is installed with it. PyPI has it ready-made for Linux on x86-64 and on arm64 with glibc 2.28
or newer, and for macOS on Apple silicon. Elsewhere, installing Pivot builds it from its source,
which takes [Rust](https://rustup.rs) 1.98 or newer.

## Installing with Optional Dependencies

### Remote Storage

For pushing/pulling cached outputs to S3 or Google Cloud Storage:

```bash
uv add "pivot[s3]"   # s3:// remotes
uv add "pivot[gcs]"  # gs:// remotes
```

### Matplotlib Plots

For stages that return figures tagged `plot`:

```bash
uv add "pivot[matplotlib]"
```

### All Optional Dependencies

```bash
uv add "pivot[s3,gcs,matplotlib]"
```

## Development Installation

For contributing to Pivot:

```bash
# Clone the repository
git clone https://github.com/sjawhar/pivot.git
cd pivot

# Install with uv
uv sync --active
```

In the repository, `uv sync` builds `incremental-python` from `packages/incremental-python`, with
Rust 1.98 or newer ([Getting Started](../contributing/setup.md#manual-setup)).

## Verifying Installation

```bash
# List available commands
pivot --help
```

## Next Steps

- [Quick Start Tutorial](quickstart.md) - Build your first pipeline
- [Guides](../guides/watch-mode.md) - Watch mode, multi-pipeline projects, remote storage, CI

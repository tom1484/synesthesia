"""Three-way planning for code sync between a local and a remote working tree.

A per-instance *base* manifest records the content both sides agreed on at the
last successful sync. Comparing each side against the base (by content hash,
never by timestamp) tells us who changed what:

    source changed, destination not   -> copy (or delete, if removed at source)
    destination changed, source not   -> leave alone (sync the other way)
    both changed to different content -> conflict, refused unless forced
"""
from __future__ import annotations

from dataclasses import dataclass, field

Manifest = dict[str, str]

DEFAULT_EXCLUDES = [
    # version control and tooling state
    ".git/", ".mlinfra/", ".DS_Store", "__pycache__/", "*.pyc", "*.pyo", "*.egg-info/",
    ".ipynb_checkpoints/", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", ".venv/", "venv/",
    # training outputs, data and caches (live in /workspace/{checkpoints,outputs,datasets}).
    # Anchored to the repo root: e.g. rl_games/configs/smac/runs/ is tracked source.
    "/runs/", "/outputs/", "/wandb/", "/videos/", "/checkpoints/", "/datasets/", "/pretrained/",
    "/demonstration-*/", "*.pth", "*.pt", "*.ckpt", "*.tmp",
    # credentials and user-specific config
    ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "*credentials*.json",
    "*sa-key*.json", "/infra/config.yaml",
]


@dataclass
class Plan:
    copy: list[str] = field(default_factory=list)
    delete: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    dst_only_changes: list[str] = field(default_factory=list)
    unchanged: int = 0

    @property
    def empty(self) -> bool:
        return not (self.copy or self.delete or self.conflicts)


def plan(src: Manifest, dst: Manifest, base: Manifest) -> Plan:
    p = Plan()
    for path in sorted(set(src) | set(dst) | set(base)):
        s, d, b = src.get(path), dst.get(path), base.get(path)
        if s == d:
            p.unchanged += 1
            continue
        src_changed, dst_changed = s != b, d != b
        if src_changed and not dst_changed:
            (p.delete if s is None else p.copy).append(path)
        elif dst_changed and not src_changed:
            p.dst_only_changes.append(path)
        else:
            p.conflicts.append(path)
    return p


def new_base(src: Manifest, dst_after: Manifest, base: Manifest) -> Manifest:
    """Paths identical on both sides become the new agreed state; everything
    else keeps its old base entry so pending changes stay visible."""
    out: Manifest = {}
    for path in set(src) | set(dst_after) | set(base):
        if src.get(path) == dst_after.get(path):
            if src.get(path) is not None:
                out[path] = src[path]
        elif path in base:
            out[path] = base[path]
    return out


def apply(dst: Manifest, src: Manifest, copied: list[str], deleted: list[str]) -> Manifest:
    """Destination manifest after copying/deleting the given paths."""
    out = dict(dst)
    for path in copied:
        out[path] = src[path]
    for path in deleted:
        out.pop(path, None)
    return out


def load_patterns(root) -> list[str]:
    """Default excludes plus the project's .syncignore (gitignore-like subset)."""
    pats = list(DEFAULT_EXCLUDES)
    f = root / ".syncignore"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                pats.append(line)
    return pats

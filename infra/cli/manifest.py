"""Content manifest of a source tree: {relative_path: digest}.

Runs locally and on remote instances (piped over ssh to any python3 >= 3.8),
so it must stay standard-library only and Python 3.8 compatible.

Usage: python3 manifest.py ROOT [EXCLUDE_PATTERN ...]   -> JSON on stdout

Digest is sha256 of the content, plus ':x' for executable files and a
'link:' prefix for symlinks, so mode and symlink changes are also detected.
"""
import fnmatch
import hashlib
import json
import os
import sys


def is_excluded(rel, name, is_dir, patterns):
    """gitignore-like subset: 'dir/' matches directories, a leading '/'
    anchors to the root, patterns with '/' match the whole relative path,
    other patterns match the basename anywhere."""
    for pat in patterns:
        dir_only = pat.endswith("/")
        p = pat.rstrip("/")
        if dir_only and not is_dir:
            continue
        if p.startswith("/"):
            if fnmatch.fnmatchcase(rel, p[1:]):
                return True
        elif "/" in p:
            if fnmatch.fnmatchcase(rel, p):
                return True
        elif fnmatch.fnmatchcase(name, p):
            return True
    return False


def digest(path):
    if os.path.islink(path):
        return "link:" + hashlib.sha256(os.readlink(path).encode()).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() + (":x" if os.access(path, os.X_OK) else "")


def build(root, patterns):
    out = {}
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        reldir = os.path.relpath(dirpath, root)
        reldir = "" if reldir == "." else reldir
        keep = []
        for d in sorted(dirnames):
            rel = os.path.join(reldir, d)
            full = os.path.join(dirpath, d)
            if is_excluded(rel, d, True, patterns):
                continue
            if os.path.islink(full):  # symlinked dir: record the link, don't descend
                out[rel] = digest(full)
                continue
            keep.append(d)
        dirnames[:] = keep
        for f in filenames:
            rel = os.path.join(reldir, f)
            if is_excluded(rel, f, False, patterns):
                continue
            try:
                out[rel] = digest(os.path.join(dirpath, f))
            except (FileNotFoundError, PermissionError):
                pass
    return out


if __name__ == "__main__":
    json.dump(build(sys.argv[1], sys.argv[2:]), sys.stdout, sort_keys=True)

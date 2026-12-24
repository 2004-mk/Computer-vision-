"""Full verified project backup, then guarded T5.12 offline update.

Run from the AR_Word_Search project root using the existing .venv_t5.
The backup is a sibling directory, not inside the project.
The update payload is embedded; no downloads or Git pull are performed.
"""
from pathlib import Path
from datetime import datetime
import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zlib

PAYLOAD = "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"


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def file_digest(path):
    return digest(path.read_bytes()) if path.is_file() else None


def is_link(path):
    return path.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(path)


def inventory(root, verify=False):
    """Include hidden files/directories and preserve link references, not external targets."""
    def fail(error):
        raise error
    result = {}
    for folder, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in dirs + files:
            path = Path(folder) / name
            key = path.relative_to(root).as_posix()
            if is_link(path):
                result[key] = ("link", os.readlink(path))
                if name in dirs:
                    dirs.remove(name)
            elif path.is_dir():
                result[key] = ("dir",)
            elif path.is_file():
                size = path.stat().st_size
                if verify:
                    with path.open("rb") as file:
                        result[key] = ("file", size, hashlib.file_digest(file, "sha256").hexdigest())
                else:
                    result[key] = ("file", size)
            else:
                raise RuntimeError(f"Unsupported filesystem entry: {path}")
    return result


def make_backup(root):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = root.parent / (root.name + "_FULL_BACKUP_" + stamp)
    preliminary = inventory(root)
    size = sum(v[1] for v in preliminary.values() if v[0] == "file")
    free = shutil.disk_usage(root.parent).free
    print(f"Project: {size/1024**3:.2f} GiB; free: {free/1024**3:.2f} GiB", flush=True)
    if free < size + 64*1024**2:
        raise RuntimeError("Not enough disk space for full backup. Nothing updated.")
    print("Creating full backup:", backup, flush=True)
    if os.name == "nt":
        # No /MIR, /PURGE, or deletion of source files. Copy junctions and links as links.
        result = subprocess.run(["robocopy", str(root), str(backup), "/E", "/COPY:DAT",
                                 "/DCOPY:DAT", "/R:1", "/W:1", "/SL", "/SJ",
                                 "/NFL", "/NDL", "/NP"])
        if result.returncode >= 8:
            raise RuntimeError(f"Backup failed (Robocopy {result.returncode}): {backup}")
    else:
        shutil.copytree(root, backup, symlinks=True)
    print("Verifying all regular file contents (SHA-256)...", flush=True)
    original, copied = inventory(root, verify=True), inventory(backup, verify=True)
    if original != copied:
        differences = sorted(k for k in original.keys() | copied.keys()
                             if original.get(k) != copied.get(k))
        raise RuntimeError("Backup verification failed, no update: " + ", ".join(differences[:8]))
    print("FULL BACKUP VERIFIED:", backup, flush=True)
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-only", action="store_true", help="Only make a verified full backup")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if not (root/"src/T4/runtime.py").is_file() or not (root/"src/T5/integration.py").is_file():
        raise RuntimeError("Run from the AR_Word_Search project root.")
    payload = json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
    pending = []
    if not args.backup_only:
        for name, row in payload.items():
            dest = root/name
            data = base64.b64decode(row["content"])
            if digest(data) != row["after"]:
                raise RuntimeError("Corrupt update payload: " + name)
            current = file_digest(dest)
            if current == row["after"]:
                continue
            if current != row["before"]:
                raise RuntimeError("STOP: Local version differs: " + name + ". No update made.")
            pending.append((name, dest, data, row["before"]))
    backup = make_backup(root)
    if args.backup_only:
        return
    if not pending:
        print("T5.12 already installed. Full backup created.")
        return
    # Verify target versions again after backup.
    for name,dest,data,before in pending:
        if file_digest(dest) != before:
            raise RuntimeError("STOP: Project changed during backup: " + name)
    installed = []
    try:
        for name,dest,data,before in pending:
            dest.parent.mkdir(parents=True,exist_ok=True)
            installed.append((name,dest))
            dest.write_bytes(data)
            if file_digest(dest) != digest(data):
                raise OSError("Update verification failed: " + name)
        print("Running T5 regression tests...", flush=True)
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests/T5","-p","test_*.py"],
                       cwd=root,check=True)
        print("T5.12 INSTALLED:",len(pending),"files")
        print("Backup:",backup)
    except BaseException:
        print("Update/test failed; restoring changed files from backup.",flush=True)
        for name,dest in reversed(installed):
            saved = backup/name
            if saved.is_file():
                shutil.copy2(saved,dest)
            else:
                dest.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("STOP:",error)
        sys.exit(1)

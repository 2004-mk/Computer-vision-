"""Install only on the inspected T5 project, with backup and hash guard."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

PACKAGE = Path(__file__).resolve().parent
ROOT = Path.cwd()
def digest(path):
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

if not (ROOT / "src/T4/runtime.py").is_file() or not (ROOT / "src/T5/integration.py").is_file():
    raise SystemExit("Open PowerShell in your AR_Word_Search project root first.")
manifest = json.loads((PACKAGE / "manifest.json").read_text())
pending = []
for name, hashes in manifest.items():
    source = PACKAGE / "payload" / name
    target = ROOT / name
    if digest(source) != hashes["after"]:
        raise SystemExit("Damaged package: " + name)
    current = digest(target)
    if current == hashes["after"]:
        continue
    if current != hashes["before"]:
        raise SystemExit("STOP: locally changed file: " + name + ". Nothing was modified.")
    pending.append((name, source, target))
if not pending:
    raise SystemExit("T5.9 already installed.")
backup = ROOT / "backups" / ("T5_09_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
for name, source, target in pending:
    if target.exists():
        saved = backup / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, saved)
installed = []
try:
    for name, source, target in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        installed.append((name,target))
        shutil.copy2(source, target)
        if digest(target) != manifest[name]["after"]:
            raise OSError("Verification failed: " + name)
except Exception:
    for name,target in reversed(installed):
        saved = backup / name
        if saved.is_file():
            shutil.copy2(saved,target)
        else:
            target.unlink(missing_ok=True)
    raise
print("T5.9 installed:", len(pending), "files")
print("Backup:", backup)

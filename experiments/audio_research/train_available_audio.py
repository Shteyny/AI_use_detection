"""Resume local research training from already downloaded MLAAD samples."""

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("AI_USE_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("AI_USE_TRAINING_OUTPUT", ROOT / "reports/audio-research"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "reports").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
source = ROOT / "scripts/prepare_modern_audio.py"
spec = importlib.util.spec_from_file_location("modern", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tree = ast.parse(source.read_text(encoding="utf8"))
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
nodes = []
for node in main.body:
    if isinstance(node, ast.FunctionDef):
        break
    if (
        isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "notice"
    ):
        continue
    if (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "mkdir"
    ):
        continue
    nodes.append(node)
exec(
    compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"),
    module.__dict__,
)
rows, missing = [], []
for task in module.tasks:
    source_id = hashlib.sha256(task["source"].encode()).hexdigest()[:20]
    path = ROOT / "data/processed/audio-modern" / (source_id + ".npz")
    if path.is_file():
        rows.append(
            {**task, "path": str(path), "source_id": source_id, "language": "en"}
        )
    else:
        missing.append(task)
asv = json.loads((ROOT / "data/processed/asvspoof-demo/splits.json").read_text())
rows = [r for r in asv if r["split"] != "test"] + rows
manifest = OUT / "splits.json"
manifest.write_text(json.dumps(rows, indent=2), encoding="utf8")
from ai_use_detection.training.data import read_manifest, validate_splits

validated = read_manifest(manifest)
validate_splits(validated)
info = {
    "dataset": "ASVspoof train/validation plus available MLAAD-tiny",
    "revision": module.revision,
    "missing_samples": len(missing),
    "counts": dict(Counter(f"{r['split']}:{r['label']}" for r in rows)),
    "limitations": "Partial download; English only; four narrators; research use only. ASVspoof test excluded.",
}
(OUT / "dataset_audit.json").write_text(json.dumps(info, indent=2), encoding="utf8")
print(json.dumps(info, indent=2), flush=True)
env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
subprocess.run(
    [
        sys.executable,
        "-B",
        str(ROOT / "scripts/train_transfer.py"),
        str(manifest),
        "--kind",
        "audio",
        "--encoder",
        os.environ.get("AI_USE_WAVLM_PATH", str(ROOT / "checkpoints/wavlm-base-plus")),
        "--output",
        str(OUT / "audio-wavlm-modern.json"),
        "--cache",
        str(OUT / "features.npz"),
        "--batch-size",
        "8",
    ],
    cwd=OUT,
    env=env,
    check=True,
)

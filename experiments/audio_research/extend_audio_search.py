"""Additional feature-statistic ablations, using validation labels only."""

import json
from pathlib import Path

source = Path(__file__).with_name("search_audio_models.py")
namespace = {"__file__": str(source)}
exec(
    compile(
        source.read_text().split("all_columns = np.arange")[0], str(source), "exec"
    ),
    namespace,
)
np = namespace["np"]
X = namespace["X"]
OUT = namespace["OUT"]
DEST = namespace["DEST"]
namespace["records"] = json.loads((DEST / "validation_search.json").read_text())
namespace["best"] = json.loads((DEST / "best_validation.json").read_text())["objective"]
blocks = X.shape[1] // 1536
variants = {}
for block in range(blocks):
    for statistic, offset in [("mean", 0), ("std", 768)]:
        variants[f"layer{block}-{statistic}"] = np.arange(
            block * 1536 + offset, block * 1536 + offset + 768
        )
for statistic, offset in [("mean", 0), ("std", 768)]:
    variants[f"all-{statistic}"] = np.concatenate(
        [
            np.arange(block * 1536 + offset, block * 1536 + offset + 768)
            for block in range(blocks)
        ]
    )
for name, columns in variants.items():
    for strength in [1e-6, 1e-5, 1e-4, 1e-3, 0.01]:
        model = namespace["Pipeline"](
            [
                ("scale", namespace["StandardScaler"]()),
                (
                    "head",
                    namespace["LogisticRegression"](
                        C=strength, max_iter=1500, random_state=42
                    ),
                ),
            ]
        )
        namespace["run"](f"ablation-{name}-C{strength}", model, columns)
print("Feature-statistic ablation finished; test not evaluated.", flush=True)

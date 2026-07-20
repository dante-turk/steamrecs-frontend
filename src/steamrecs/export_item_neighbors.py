from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from scipy.sparse import load_npz


def export_neighbors(artifact_path: Path, output_path: Path, neighbors: int) -> None:
    artifact = joblib.load(artifact_path)
    model = artifact["model"]
    idx_to_item = artifact["idx_to_item"]
    user_item = load_npz(artifact["matrix_path"]).tocsr()
    item_user = user_item.T.tocsr()

    distances, neighbor_idxs = model.kneighbors(item_user, return_distance=True)
    payload = {}
    for item_idx, appid in idx_to_item.items():
        rows = []
        for distance, neighbor_idx in zip(distances[int(item_idx)], neighbor_idxs[int(item_idx)]):
            neighbor_idx = int(neighbor_idx)
            if neighbor_idx == int(item_idx):
                continue
            similarity = 1.0 - float(distance)
            if similarity <= 0:
                continue
            rows.append(
                {
                    "appid": int(idx_to_item[neighbor_idx]),
                    "similarity": similarity,
                }
            )
            if len(rows) >= neighbors:
                break
        payload[str(appid)] = rows

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"exported neighbors for {len(payload)} games to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained item neighbors for lightweight Vercel serving.")
    parser.add_argument("--artifact", default="artifacts/itemknn.joblib")
    parser.add_argument("--output", default="artifacts/item_neighbors.json")
    parser.add_argument("--neighbors", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_neighbors(Path(args.artifact), Path(args.output), args.neighbors)


if __name__ == "__main__":
    main()

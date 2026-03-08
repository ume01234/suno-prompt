"""
CLIP埋め込みの事前計算スクリプト

実行:
    pip install -r requirements.txt
    python scripts/embed_images.py

出力:
    data/embeddings.json    - 各画像のCLIPベクトル
    data/similarity_map.json - 各画像の類似画像Top10リスト
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

ROOT = Path(__file__).parent.parent
IMAGES_DIR = ROOT / "images"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

EMBEDDINGS_FILE = DATA_DIR / "embeddings.json"
SIMILARITY_FILE = DATA_DIR / "similarity_map.json"
TOP_K = 10

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_clip():
    print("CLIPモデルを読み込み中 (初回はダウンロードあり)...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor


def embed_images(model, processor):
    image_files = sorted(
        f for f in IMAGES_DIR.iterdir() if f.suffix.lower() in SUPPORTED_EXTS
    )
    print(f"{len(image_files)}枚の画像を処理中...\n")

    embeddings = {}
    for i, img_path in enumerate(image_files, 1):
        print(f"  [{i:2d}/{len(image_files)}] {img_path.name}")
        try:
            image = Image.open(img_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                features = model.get_image_features(**inputs)
                # transformers 5.x では ModelOutput オブジェクトが返る場合がある
                if not isinstance(features, torch.Tensor):
                    features = features.image_embeds if hasattr(features, "image_embeds") else features.pooler_output
                features = features / features.norm(dim=-1, keepdim=True)
            embeddings[img_path.name] = features[0].tolist()
        except Exception as e:
            print(f"    ⚠️  スキップ: {e}")

    return embeddings


def compute_similarity_map(embeddings: dict) -> dict:
    filenames = list(embeddings.keys())
    vectors = np.array([embeddings[f] for f in filenames], dtype=np.float32)

    # 正規化済みベクトルの内積 = コサイン類似度
    sim_matrix = vectors @ vectors.T

    similarity_map = {}
    for i, fname in enumerate(filenames):
        scores = sim_matrix[i]
        ranked = [filenames[j] for j in np.argsort(-scores) if j != i]
        similarity_map[fname] = ranked[:TOP_K]

    return similarity_map


def main():
    print("=" * 50)
    print("Step 1: CLIP埋め込み計算")
    print("=" * 50)

    model, processor = load_clip()

    print("\n--- 埋め込み計算 ---")
    embeddings = embed_images(model, processor)

    with open(EMBEDDINGS_FILE, "w") as f:
        json.dump(embeddings, f)
    print(f"\n✅ 保存: {EMBEDDINGS_FILE.relative_to(ROOT)}")

    print("\n--- 類似度マップ計算 ---")
    similarity_map = compute_similarity_map(embeddings)

    with open(SIMILARITY_FILE, "w") as f:
        json.dump(similarity_map, f, indent=2, ensure_ascii=False)
    print(f"✅ 保存: {SIMILARITY_FILE.relative_to(ROOT)}")

    print(f"\n完了! 処理画像数: {len(embeddings)}")
    print("次: python -m http.server 8000 でサーバーを起動し、index.html を開いてください。")


if __name__ == "__main__":
    main()

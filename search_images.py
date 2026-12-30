import argparse
import glob
import os
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

import warnings
warnings.filterwarnings('ignore')

MODEL_ID = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_image_paths(folder: str):
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)

def build_index(folder: str, out_file: str = "image_index.npz", batch_size: int = 32):
    paths = get_image_paths(folder)
    if not paths:
        raise RuntimeError(f"No images found in {folder}")

    processor = CLIPProcessor.from_pretrained(MODEL_ID, local_files_only = True)
    model = CLIPModel.from_pretrained(MODEL_ID, local_files_only= True).to(DEVICE)
    model.eval()

    all_vec = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i+batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images = imgs, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            feats = feats if isinstance(feats, torch.Tensor) else feats.pooler_output
            feats = feats / feats.norm(dim = -1, keepdim = True)
            all_vec.append(feats.cpu().numpy().astype(np.float32))
    embeddings = np.vstack(all_vec)
    np.savez(out_file, paths = np.array(paths), embeddings = embeddings)
    print(f"Saved {len(paths)} images embeddings in {out_file}")

def search(query: str, index_file: str = "image_index.npz", top_k: int = 3):
    data = np.load(index_file, allow_pickle = True)
    paths = data["paths"]
    embeddings = data["embeddings"]

    processor = CLIPProcessor.from_pretrained(MODEL_ID, local_files_only = True)
    model = CLIPModel.from_pretrained(MODEL_ID, local_files_only= True).to(DEVICE)
    model.eval()

    inputs = processor(text = query, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        text_feats = model.get_text_features(**inputs)
        text_feats = text_feats if isinstance(text_feats, torch.Tensor) else text_feats.pooler_output
        text_feats = text_feats / text_feats.norm(dim = -1, keepdim = True)
        q_vec = text_feats.cpu().numpy().astype(np.float32)[0]
    scores = embeddings @ q_vec
    top_idx = np.argsort(-scores)[:top_k]

    print(f"\nQuery: '{query}'")
    for rank, idx in enumerate(top_idx, start = 1):
        print(f"{rank}. score = {scores[idx]:.3f}  ->   {paths[idx]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub_parser = parser.add_subparsers(dest="cmd", required=True)
    
    p_idx = sub_parser.add_parser("index")
    p_idx.add_argument("--folder", default = "./images")
    p_idx.add_argument("--out_file", default = "image_index.npz")

    p_q = sub_parser.add_parser("search")
    p_q.add_argument("--query", required = True)
    p_q.add_argument("--index_file", default = "image_index.npz")
    p_q.add_argument("--top_k", type = int, default = 3)

    args = parser.parse_args()
    if args.cmd == "index":
        build_index(args.folder, args.out_file)
    else:
        search(args.query, args.index_file, args.top_k)
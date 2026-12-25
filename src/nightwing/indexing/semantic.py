"""Semantic search over frames with CLIP embeddings.

Real footage gets an image embedding per keyframe, so a query like
"red car parked on the street" can find frames whose *pixels* match, even if
the caption used different words or missed the object. Simulated frames have
no pixels; for those we embed the caption with CLIP's text tower instead.

Vectors are L2-normalised float16 blobs in the `embeddings` table. Search is a
brute-force dot product in NumPy, which is ~5 ms for 100k frames. Past a few
million frames this is where FAISS or sqlite-vec would slot in.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .store import FrameIndex

MODEL_TAG = "clip-vit-b32"


class SemanticIndex:
    def __init__(self, index: FrameIndex, encoder=None):
        self.index = index
        self._encoder = encoder
        self._cache: tuple[int, np.ndarray, np.ndarray] | None = None

    @property
    def encoder(self):
        if self._encoder is None:
            from ..perception.vlm import clip_model

            self._encoder = clip_model()
        return self._encoder

    def add(self, frame_ids: list[int], vectors: np.ndarray, model: str = MODEL_TAG) -> None:
        v = vectors.astype(np.float16)
        self.index.add_embeddings((int(fid), model, int(v.shape[1]), v[i].tobytes()) for i, fid in enumerate(frame_ids))
        self._cache = None

    def embed_captions(self, batch: int = 256, only_missing: bool = True) -> int:
        """Embed captions of frames that have no vector yet (simulated footage)."""
        sql = "SELECT frame_id, description FROM frames"
        if only_missing:
            sql += " WHERE frame_id NOT IN (SELECT frame_id FROM embeddings)"
        rows = self.index.query(sql)
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            vecs = self.encoder.embed_texts([r[1][:300] for r in chunk])
            self.add([r[0] for r in chunk], vecs, MODEL_TAG + ":text")
        return len(rows)

    def _matrix(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.index.count("embeddings")
        if self._cache is None or self._cache[0] != n:
            rows = self.index.query("SELECT frame_id, vec FROM embeddings ORDER BY frame_id")
            if not rows:
                return np.zeros(0, dtype=np.int64), np.zeros((0, 512), dtype=np.float32)
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            mat = np.stack([np.frombuffer(r[1], dtype=np.float16) for r in rows]).astype(np.float32)
            self._cache = (n, ids, mat)
        return self._cache[1], self._cache[2]

    def search(self, query: str, k: int = 8, image_only: bool = False) -> list[dict[str, Any]]:
        ids, mat = self._matrix()
        if len(ids) == 0:
            return []
        q = self.encoder.embed_texts([f"an aerial drone photo of {query}"])[0]
        scores = mat @ q
        if image_only:
            models = {r[0]: r[1] for r in self.index.query("SELECT frame_id, model FROM embeddings")}
            mask = np.array([not models.get(int(i), "").endswith(":text") for i in ids])
            scores = np.where(mask, scores, -1.0)
        top = np.argsort(-scores)[:k]
        out = []
        for i in top:
            fr = self.index.query("SELECT frame_id, ts, description, image_path, camera_zone FROM frames WHERE frame_id=?",
                                  (int(ids[i]),))
            if fr:
                d = dict(fr[0])
                d["score"] = round(float(scores[i]), 4)
                out.append(d)
        return out

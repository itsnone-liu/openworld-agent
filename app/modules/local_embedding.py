"""轻量本地 embedding — fastembed"""
import logging, hashlib
import numpy as np
logger = logging.getLogger(__name__)
_model = None

def _get_model():
    global _model
    if _model is None:
        try:
            from fastembed import TextEmbedding
            _model = TextEmbedding('BAAI/bge-small-zh-v1.5')
            logger.info("fastembed loaded (bge-small-zh-v1.5)")
        except:
            _model = False
    return _model if _model is not False else None

def get_embedding(text):
    model = _get_model()
    if model:
        try: return list(model.embed([text[:512]]))[0]
        except: pass
    seed = int(hashlib.md5(text.encode()).hexdigest(), 16)
    vec = np.random.default_rng(seed).normal(0,1,512).astype(float)
    norm = np.linalg.norm(vec)
    return (vec/norm).tolist() if norm else [0.0]*512

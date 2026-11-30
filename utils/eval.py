import numpy as np
from scipy import sparse

def footprint_masks(est, idx, frac=0.2):
    """Sparse (pixels x n) mask: 1 where a footprint exceeds frac * its own peak."""
    A = sparse.csc_matrix(est.A)[:, idx]
    peak = A.max(axis=0).toarray().ravel()
    A = A.tocoo()
    keep = A.data > frac * peak[A.col]
    return sparse.csc_matrix((np.ones(keep.sum(), dtype=np.float32),
                              (A.row[keep], A.col[keep])), shape=A.shape)

def unmatched(estA, idxA, estB, idxB, iou_thr=0.3):
    MA, MB = footprint_masks(estA, idxA), footprint_masks(estB, idxB)
    inter = (MA.T @ MB).toarray()                       # shared pixels, all pairs
    areaA = np.asarray(MA.sum(axis=0)).ravel()[:, None]
    areaB = np.asarray(MB.sum(axis=0)).ravel()[None, :]
    iou = inter / (areaA + areaB - inter)
    return [int(idxA[k]) for k in np.where(iou.max(axis=1) < iou_thr)[0]]
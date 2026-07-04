"""Image alignment — register auxiliary maps onto the reference (anchor) frame.

Backends
--------
* ``sift``     — Classical SIFT + FLANN + Lowe ratio + USAC_MAGSAC homography.
                 Always available via OpenCV. Robust baseline.
* ``orb``      — ORB + BF + USAC_MAGSAC. Faster than SIFT, slightly less robust.
                 Patent-free, always available.
* ``xfeat``    — XFeat (CVPR 2024). 5x faster than SuperPoint, CPU-friendly,
                 Apache-2.0. Requires ``pip install torch``.
* ``lightglue``— ALIKED + LightGlue (ICCV 2023, 1st place IMC 2024).
                 Requires ``pip install lightglue``. Best accuracy/speed.
* ``loftr``    — LoFTR detector-free dense matcher (kornia). Strong on low-texture
                 map regions. Requires ``pip install kornia``.

All backends return a warped image in the reference image's pixel frame. The
underlying homography is estimated with ``cv2.USAC_MAGSAC`` (the 2024 SOTA
RANSAC variant) and refined with ``cv2.findTransformECC`` for sub-pixel accuracy
when possible.
"""
from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np

from .config import Config

logger = logging.getLogger(__name__)


class ImageAligner:
    """Multi-backend image aligner that warps secondary maps onto the anchor."""

    BACKENDS = ("sift", "orb", "xfeat", "lightglue", "loftr")

    def __init__(
        self,
        backend: str | None = None,
        max_features: int = 4000,
        good_match_percent: float = 0.15,
        lowe_ratio: float = 0.75,
        ransac_threshold: float = 5.0,
        device: str | None = None,
    ):
        self.backend = backend or Config.ALIGNMENT_BACKEND
        if self.backend not in self.BACKENDS:
            raise ValueError(
                f"Unknown alignment backend '{self.backend}'. "
                f"Choose from {self.BACKENDS}"
            )
        self.max_features = max_features
        self.good_match_percent = good_match_percent
        self.lowe_ratio = lowe_ratio
        self.ransac_threshold = ransac_threshold
        self.device = device or Config.resolve_device()
        self._init_backend()

    # ------------------------------------------------------------------
    def _init_backend(self):
        """Lazily initialise the chosen backend's detector/matcher."""
        self._xfeat = None
        self._lightglue_extractor = None
        self._lightglue_matcher = None
        self._loftr = None

        if self.backend == "sift":
            self._detector = cv2.SIFT_create(self.max_features)
            self._matcher = cv2.FlannBasedMatcher(
                dict(algorithm=1, trees=5), dict(checks=50)
            )
            logger.info("Aligner backend: SIFT + FLANN")
        elif self.backend == "orb":
            self._detector = cv2.ORB_create(self.max_features)
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            logger.info("Aligner backend: ORB + BFMatcher")
        elif self.backend == "xfeat":
            from .models import load_xfeat
            self._xfeat = load_xfeat(self.device, top_k=self.max_features)
            logger.info("Aligner backend: XFeat (device=%s)", self.device)
        elif self.backend == "lightglue":
            from .models import load_lightglue
            self._lightglue_extractor, self._lightglue_matcher = load_lightglue(
                self.device, max_num_keypoints=self.max_features
            )
            logger.info("Aligner backend: ALIKED + LightGlue (device=%s)", self.device)
        elif self.backend == "loftr":
            from .models import load_loftr
            self._loftr = load_loftr(self.device, pretrained="outdoor")
            logger.info("Aligner backend: LoFTR (device=%s)", self.device)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    # ------------------------------------------------------------------
    def align(
        self,
        reference_img: np.ndarray,
        target_img: np.ndarray,
        refine_ecc: bool = True,
    ) -> np.ndarray:
        """Warp ``target_img`` so it is pixel-aligned with ``reference_img``.

        Parameters
        ----------
        reference_img : np.ndarray
            The anchor image (H, W, 3) BGR.
        target_img : np.ndarray
            The image to be warped onto the anchor frame.
        refine_ecc : bool
            If True, run a few iterations of ``cv2.findTransformECC`` after the
            homography is fit, for sub-pixel alignment.

        Returns
        -------
        np.ndarray
            Warped target image of the same shape as ``reference_img``.
        """
        if reference_img.shape != target_img.shape:
            logger.debug(
                "Resizing target %s -> reference %s",
                target_img.shape, reference_img.shape,
            )

        try:
            homography = self._estimate_homography(reference_img, target_img)
        except Exception as e:
            logger.warning("Homography estimation failed (%s); returning unaligned copy.", e)
            return cv2.resize(
                target_img,
                (reference_img.shape[1], reference_img.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        if homography is None:
            logger.warning("No homography produced; returning unaligned copy.")
            return cv2.resize(
                target_img,
                (reference_img.shape[1], reference_img.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        if refine_ecc:
            homography = self._ecc_refine(reference_img, target_img, homography)

        h, w = reference_img.shape[:2]
        aligned = cv2.warpPerspective(
            target_img, homography, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        logger.info("Image aligned with backend='%s'.", self.backend)
        return aligned

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------
    def _estimate_homography(self, ref: np.ndarray, tgt: np.ndarray):
        if self.backend in ("sift", "orb"):
            return self._homography_classical(ref, tgt)
        if self.backend == "xfeat":
            return self._homography_xfeat(ref, tgt)
        if self.backend == "lightglue":
            return self._homography_lightglue(ref, tgt)
        if self.backend == "loftr":
            return self._homography_loftr(ref, tgt)
        raise RuntimeError(f"Backend '{self.backend}' not wired up.")

    def _homography_classical(self, ref: np.ndarray, tgt: np.ndarray):
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        tgt_gray = cv2.cvtColor(tgt, cv2.COLOR_BGR2GRAY)
        kp1, des1 = self._detector.detectAndCompute(ref_gray, None)
        kp2, des2 = self._detector.detectAndCompute(tgt_gray, None)
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return None

        matches = self._matcher.knnMatch(des1, des2, k=2)
        good = []
        for pair in matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.lowe_ratio * n.distance:
                good.append(m)

        if len(good) < 4:
            logger.warning("Only %d good matches (<4); cannot fit homography.", len(good))
            return None

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 2)
        return self._fit_homography(pts1, pts2, good)

    def _homography_xfeat(self, ref: np.ndarray, tgt: np.ndarray):
        import torch
        ref_t = self._to_tensor(ref, self.device)
        tgt_t = self._to_tensor(tgt, self.device)
        with torch.no_grad():
            mkpts0, mkpts1 = self._xfeat.match_xfeat(ref_t, tgt_t, min_cossim=0.82)
        if mkpts0 is None or len(mkpts0) < 4:
            return None
        return self._fit_homaxy_from_pts(mkpts0.cpu().numpy(), mkpts1.cpu().numpy())

    def _homography_lightglue(self, ref: np.ndarray, tgt: np.ndarray):
        import torch
        from lightglue.utils import load_image, rbd

        ref_t = load_image_from_array(ref, self.device)
        tgt_t = load_image_from_array(tgt, self.device)
        with torch.no_grad():
            f0 = self._lightglue_extractor.extract(ref_t)
            f1 = self._lightglue_extractor.extract(tgt_t)
            m = self._lightglue_matcher({"image0": f0, "image1": f1})
            m = rbd(m)
            f0 = rbd(f0)
            f1 = rbd(f1)
            idx0 = m["matches"][..., 0]
            idx1 = m["matches"][..., 1]
            kpts0 = f0["keypoints"][idx0].cpu().numpy()
            kpts1 = f1["keypoints"][idx1].cpu().numpy()
        if len(kpts0) < 4:
            return None
        return self._fit_homaxy_from_pts(kpts0, kpts1)

    def _homography_loftr(self, ref: np.ndarray, tgt: np.ndarray):
        import torch
        import kornia as K

        ref_t = K.color.rgb_to_grayscale(
            torch.from_numpy(ref[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ).to(self.device)
        tgt_t = K.color.rgb_to_grayscale(
            torch.from_numpy(tgt[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ).to(self.device)
        with torch.no_grad():
            inp = {"image0": ref_t, "image1": tgt_t}
            self._loftr(inp)
            kpts0 = inp["keypoints0"].cpu().numpy()
            kpts1 = inp["keypoints1"].cpu().numpy()
        if len(kpts0) < 4:
            return None
        return self._fit_homaxy_from_pts(kpts0, kpts1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _fit_homography(self, pts_ref: np.ndarray, pts_tgt: np.ndarray, good):
        """SIFT/ORB path — points1 is in the reference frame, points2 in target."""
        H, mask = cv2.findHomography(
            pts_tgt, pts_ref,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=10000,
            confidence=0.999,
        )
        if mask is not None:
            inliers = int(mask.sum())
            logger.info(
                "Homography: %d/%d inliers (%.1f%%)",
                inliers, len(good), 100.0 * inliers / max(1, len(good)),
            )
        return H

    def _fit_homaxy_from_pts(self, pts_ref: np.ndarray, pts_tgt: np.ndarray):
        """Generic path — pts_ref are coordinates in the reference image."""
        H, mask = cv2.findHomography(
            pts_tgt, pts_ref,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=10000,
            confidence=0.999,
        )
        if mask is not None:
            inliers = int(mask.sum())
            logger.info(
                "Homography: %d/%d inliers (%.1f%%)",
                inliers, len(pts_ref), 100.0 * inliers / max(1, len(pts_ref)),
            )
        return H

    def _ecc_refine(
        self, ref: np.ndarray, tgt: np.ndarray, init_h: np.ndarray
    ) -> np.ndarray:
        """Sub-pixel refinement via findTransformECC (homography mode)."""
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        tgt_gray = cv2.cvtColor(tgt, cv2.COLOR_BGR2GRAY)
        warp = init_h.astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
        try:
            _, warp = cv2.findTransformECC(
                ref_gray, tgt_gray, warp, motionType=cv2.MOTION_HOMOGRAPHY,
                criteria=crit, inputMask=None, gaussFiltSize=5,
            )
            logger.debug("ECC refinement succeeded.")
            return warp
        except cv2.error as e:
            logger.debug("ECC refinement failed (%s); keeping MAGSAC result.", e)
            return init_h

    @staticmethod
    def _to_tensor(img: np.ndarray, device: str):
        import torch
        # Resize to <=864 px max side for stability
        h, w = img.shape[:2]
        scale = min(1.0, 864.0 / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return t.to(device)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def load_image_from_array(img: np.ndarray, device: str = "cpu"):
    """Convert a BGR uint8 HxWx3 array to a LightGlue-style CHW tensor on device."""
    import torch
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return t.to(device)

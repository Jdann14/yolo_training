import cv2
import numpy as np

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False


if HAS_ALBUMENTATIONS:
    class BrightnessCLAHE(A.ImageOnlyTransform):
        """Apply CLAHE only when mean brightness is below a threshold."""

        def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8),
                     brightness_threshold=60, always_apply=False, p=1.0):
            super().__init__(p=p)
            self.clip_limit = clip_limit
            self.tile_grid_size = tile_grid_size
            self.brightness_threshold = brightness_threshold

        def apply(self, img, **params):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            if np.mean(gray) >= self.brightness_threshold:
                return img
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit,
                tileGridSize=self.tile_grid_size,
            )
            l = clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

        def get_transform_init_args_names(self):
            return ("clip_limit", "tile_grid_size", "brightness_threshold")
else:
    BrightnessCLAHE = None

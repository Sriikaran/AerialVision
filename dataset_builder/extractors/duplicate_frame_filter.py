import cv2
from skimage.metrics import structural_similarity as ssim
import imagehash
from PIL import Image

class DuplicateFrameFilter:
    def __init__(self, ssim_threshold=0.95, hash_threshold=5):
        self.ssim_threshold = ssim_threshold
        self.hash_threshold = hash_threshold
        self.previous_frame_gray = None
        self.previous_hash = None

    def is_duplicate(self, frame_bgr):
        """
        Checks if the current frame is a perceptual duplicate of the previously accepted frame.
        Uses pHash first (fast), then SSIM (more accurate) if pHash says they are similar.
        """
        # Convert to PIL Image for hashing
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        current_hash = imagehash.phash(pil_img)
        current_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        is_dup = False
        
        if self.previous_hash is not None and self.previous_frame_gray is not None:
            # Stage 1: Perceptual Hash difference
            hash_diff = current_hash - self.previous_hash
            if hash_diff < self.hash_threshold:
                # Stage 2: SSIM for near-duplicate check
                # Resize if necessary or compute directly
                score, _ = ssim(self.previous_frame_gray, current_gray, full=True)
                if score > self.ssim_threshold:
                    is_dup = True
        
        if not is_dup:
            self.previous_hash = current_hash
            self.previous_frame_gray = current_gray
            
        return is_dup

import os
import torch
import sys
import torchvision
import numpy as np

# Fix for basicsr: No module named 'torchvision.transforms.functional_tensor'
# This was removed in newer torchvision versions.
if not hasattr(torchvision.transforms, 'functional_tensor'):
    import torchvision.transforms.functional as F
    sys.modules['torchvision.transforms.functional_tensor'] = F

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
except ImportError as e:
    print(f"Import Error: {e}")
    print("Warning: Real-ESRGAN packages not found. Please install them:")
    print("pip install basicsr realesrgan")
    RRDBNet = None
    RealESRGANer = None

class SuperResolutionModel:
    def __init__(self, model_name="RealESRGAN_x4plus", scale=4):
        """
        Initialize the Real-ESRGAN super resolution model.
        Args:
            model_name (str): Name of the pretrained model.
            scale (int): Upscaling factor (usually 4).
        """
        if RealESRGANer is None:
            raise ImportError("RealESRGANer is not installed. Please install basicsr and realesrgan.")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Real-ESRGAN on {self.device}...")

        # Setup model architecture based on name
        if model_name == 'RealESRGAN_x4plus':
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        # Half precision for faster inference on GPU
        half_precision = True if torch.cuda.is_available() else False

        self.upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            model=model,
            tile=0,        # Use tiling if running out of GPU memory (e.g., 400)
            tile_pad=10,
            pre_pad=0,
            half=half_precision,
            device=self.device
        )

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance a low-resolution frame using Real-ESRGAN.
        
        Args:
            frame (np.ndarray): Input BGR image array (OpenCV format)
            
        Returns:
            np.ndarray: Upscaled high-resolution image array
        """
        try:
            # enhance returns (output_img, mode)
            output, _ = self.upsampler.enhance(frame, outscale=4)
            
            # Convert to numpy array if it is a tensor
            if torch.is_tensor(output):
                output = output.cpu().numpy()
                
            # Ensure shape is (H, W, 3)
            if output.ndim == 3 and output.shape[0] in [1, 3]:
                output = np.transpose(output, (1, 2, 0))
                
            # Ensure values are in range [0, 255] and dtype is uint8
            if output.dtype != np.uint8:
                if output.max() <= 1.0:
                    output = output * 255.0
                output = np.clip(output, 0, 255).astype(np.uint8)
                
            # Final output must be a contiguous array to be compatible with cv2.rectangle
            return np.ascontiguousarray(output)
            
        except Exception as e:
            print(f"Error during super resolution: {e}")
            return np.ascontiguousarray(frame) # Return original frame as fallback

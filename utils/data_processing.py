import cv2
import numpy as np
import torch
from torchvision import transforms
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import IMAGE_CONFIG, MODEL_CONFIG, POSTPROCESSING_CONFIG


class ImagePreprocessor:
    def __init__(self):
        self.mean = IMAGE_CONFIG['mean']
        self.std = IMAGE_CONFIG['std']
        self.input_size = MODEL_CONFIG['input_size']
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
    
    def load_image(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法加载图像: {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    def preprocess(self, image: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int]]:
        original_size = (image.shape[0], image.shape[1])
        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0)
        return tensor, original_size
    
    def preprocess_batch(self, image_paths: List[str]) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        tensors = []
        original_sizes = []
        
        for path in image_paths:
            image = self.load_image(path)
            tensor, size = self.preprocess(image)
            tensors.append(tensor)
            original_sizes.append(size)
        
        batch_tensor = torch.cat(tensors, dim=0)
        return batch_tensor, original_sizes


class ImagePostprocessor:
    def __init__(self):
        self.min_area_threshold = POSTPROCESSING_CONFIG['min_area_threshold']
        self.connectivity = POSTPROCESSING_CONFIG['connectivity']
        self.kernel_size = POSTPROCESSING_CONFIG['morphology_kernel_size']
    
    def process_mask(self, mask: np.ndarray, original_size: Tuple[int, int]) -> np.ndarray:
        mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)
        
        kernel = np.ones((self.kernel_size, self.kernel_size), np.uint8)
        mask_processed = cv2.morphologyEx(mask_resized, cv2.MORPH_CLOSE, kernel)
        mask_processed = cv2.morphologyEx(mask_processed, cv2.MORPH_OPEN, kernel)
        
        return mask_processed
    
    def find_defects(self, mask: np.ndarray) -> List[Dict]:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, self.connectivity, cv2.CV_32S
        )
        
        defects = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_area_threshold:
                x = stats[i, cv2.CC_STAT_LEFT]
                y = stats[i, cv2.CC_STAT_TOP]
                width = stats[i, cv2.CC_STAT_WIDTH]
                height = stats[i, cv2.CC_STAT_HEIGHT]
                center_x, center_y = centroids[i]
                
                defects.append({
                    'id': i,
                    'area': int(area),
                    'x': int(x),
                    'y': int(y),
                    'width': int(width),
                    'height': int(height),
                    'center_x': float(center_x),
                    'center_y': float(center_y),
                    'bbox': (int(x), int(y), int(x + width), int(y + height))
                })
        
        return defects
    
    def calculate_defect_ratio(self, mask: np.ndarray, total_area: Optional[int] = None) -> float:
        if total_area is None:
            total_area = mask.shape[0] * mask.shape[1]
        
        defect_area = np.sum(mask > 0)
        ratio = defect_area / total_area if total_area > 0 else 0.0
        
        return ratio


def tensor_to_mask(tensor: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    if tensor.shape[0] == 2:
        prob = torch.softmax(tensor, dim=0)[1]
    else:
        prob = torch.sigmoid(tensor)
    
    mask = (prob > threshold).cpu().numpy().astype(np.uint8) * 255
    
    return mask


def load_mask(mask_path: str) -> np.ndarray:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法加载掩码图像: {mask_path}")
    return (mask > 127).astype(np.uint8) * 255

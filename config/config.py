import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_CONFIG = {
    'num_classes': 2,
    'input_size': (512, 512),
    'backbone': 'efficientnet_b4',
    'output_stride': 16,
    'pretrained': True,
    'use_enhanced_model': True,
    'use_panet': True,
    'use_attention_aspp': True,
}

BACKBONE_MAPPING = {
    'resnet50': 'resnet50',
    'resnet101': 'resnet101',
    'efficientnet_b0': 'efficientnet_b0',
    'efficientnet_b1': 'efficientnet_b1',
    'efficientnet_b2': 'efficientnet_b2',
    'efficientnet_b3': 'efficientnet_b3',
    'efficientnet_b4': 'efficientnet_b4',
    'efficientnet_b5': 'efficientnet_b5',
    'convnext_tiny': 'convnext_tiny',
    'convnext_small': 'convnext_small',
    'convnext_base': 'convnext_base',
    'convnext_large': 'convnext_large',
}

IMAGE_CONFIG = {
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225],
    'normalization_range': (0, 255),
}

DATABASE_CONFIG = {
    'db_path': os.path.join(BASE_DIR, 'data', 'defect_detection.db'),
}

PATHS = {
    'data_dir': os.path.join(BASE_DIR, 'data'),
    'raw_images_dir': os.path.join(BASE_DIR, 'data', 'raw_images'),
    'processed_images_dir': os.path.join(BASE_DIR, 'data', 'processed_images'),
    'results_dir': os.path.join(BASE_DIR, 'data', 'results'),
    'models_dir': os.path.join(BASE_DIR, 'models'),
    'logs_dir': os.path.join(BASE_DIR, 'logs'),
}

POSTPROCESSING_CONFIG = {
    'min_area_threshold': 100,
    'connectivity': 8,
    'morphology_kernel_size': 3,
}

VISUALIZATION_CONFIG = {
    'defect_color': (0, 255, 0),
    'border_color': (0, 0, 255),
    'border_thickness': 2,
    'show_area_info': True,
}

def ensure_dirs():
    for path in PATHS.values():
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

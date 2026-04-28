import os
import torch
import cv2
import numpy as np
import threading
import weakref
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from datetime import datetime
import sys
import gc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import (
    MODEL_CONFIG, 
    PATHS, 
    VISUALIZATION_CONFIG,
    ensure_dirs
)
from utils.data_processing import (
    ImagePreprocessor,
    ImagePostprocessor,
    tensor_to_mask
)
from utils.database import DefectDatabase
from models.deeplabv3_plus import get_deeplabv3_plus, load_pretrained_model
try:
    from models.enhanced_deeplabv3_plus import (
        get_enhanced_deeplabv3_plus, 
        load_pretrained_enhanced_model,
        TIMM_AVAILABLE
    )
    ENHANCED_MODEL_AVAILABLE = True
except ImportError as e:
    ENHANCED_MODEL_AVAILABLE = False
    TIMM_AVAILABLE = False


def _get_model_cache_key(
    model_path: Optional[str],
    num_classes: int,
    backbone: str,
    output_stride: int,
    use_enhanced_model: bool,
    use_panet: bool,
    use_attention_aspp: bool,
    device_str: str
) -> str:
    parts = [
        f"mp:{model_path or 'default'}",
        f"nc:{num_classes}",
        f"bb:{backbone}",
        f"os:{output_stride}",
        f"em:{use_enhanced_model}",
        f"pn:{use_panet}",
        f"aa:{use_attention_aspp}",
        f"dev:{device_str}"
    ]
    return "|".join(parts)


def _release_model_resources(model: Any) -> None:
    if model is None:
        return
    try:
        if hasattr(model, 'cpu'):
            model.cpu()
        del model
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


class ModelCache:
    _instance: Optional['ModelCache'] = None
    _lock = threading.RLock()
    
    def __new__(cls) -> 'ModelCache':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._cache: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._initialized = True
    
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            return self._cache.get(key)
    
    def put(self, key: str, model: Any) -> None:
        with self._lock:
            if key in self._cache:
                old_model = self._cache[key]
                _release_model_resources(old_model)
            self._cache[key] = model
    
    def remove(self, key: str) -> bool:
        with self._lock:
            if key in self._cache:
                model = self._cache.pop(key)
                _release_model_resources(model)
                return True
            return False
    
    def clear(self) -> None:
        with self._lock:
            for model in self._cache.values():
                _release_model_resources(model)
            self._cache.clear()
    
    def get_cache_info(self) -> Dict[str, int]:
        with self._lock:
            return {'cached_models': len(self._cache)}


class DefectDetector:
    _global_instance: Optional['DefectDetector'] = None
    _global_lock = threading.RLock()
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        config: Optional[Dict] = None,
        use_model_cache: bool = True
    ):
        ensure_dirs()
        
        self._model = None
        self._model_loaded = False
        self._model_path = model_path
        self._use_model_cache = use_model_cache
        self._model_cache_key: Optional[str] = None
        self._lock = threading.RLock()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        if config is None:
            config = {}
        
        self.num_classes = config.get('num_classes', MODEL_CONFIG['num_classes'])
        self.backbone = config.get('backbone', MODEL_CONFIG['backbone'])
        self.output_stride = config.get('output_stride', MODEL_CONFIG['output_stride'])
        self.use_enhanced_model = config.get(
            'use_enhanced_model', 
            MODEL_CONFIG.get('use_enhanced_model', False)
        )
        self.use_panet = config.get(
            'use_panet', 
            MODEL_CONFIG.get('use_panet', True)
        )
        self.use_attention_aspp = config.get(
            'use_attention_aspp', 
            MODEL_CONFIG.get('use_attention_aspp', True)
        )
        
        if self.use_enhanced_model and not ENHANCED_MODEL_AVAILABLE:
            print("[!] 增强版模型不可用，将使用原版 DeepLabV3+")
            print(f"    原因: timm 库未安装，请运行: pip install timm>=0.6.0")
            self.use_enhanced_model = False
        
        self.preprocessor = ImagePreprocessor()
        self.postprocessor = ImagePostprocessor()
        self.database = DefectDatabase()
        
        self.defect_color = VISUALIZATION_CONFIG['defect_color']
        self.border_color = VISUALIZATION_CONFIG['border_color']
        self.border_thickness = VISUALIZATION_CONFIG['border_thickness']
    
    def _compute_cache_key(self) -> str:
        return _get_model_cache_key(
            model_path=self._model_path,
            num_classes=self.num_classes,
            backbone=self.backbone,
            output_stride=self.output_stride,
            use_enhanced_model=self.use_enhanced_model,
            use_panet=self.use_panet,
            use_attention_aspp=self.use_attention_aspp,
            device_str=str(self.device)
        )
    
    def _create_model(self) -> Tuple[Any, str]:
        model_type = "原版 DeepLabV3+"
        
        if self.use_enhanced_model:
            if self._model_path and os.path.exists(self._model_path):
                model = load_pretrained_enhanced_model(
                    model_path=self._model_path,
                    num_classes=self.num_classes,
                    backbone=self.backbone,
                    output_stride=self.output_stride,
                    use_panet=self.use_panet,
                    use_attention_aspp=self.use_attention_aspp,
                    device=self.device
                )
                model_type = "增强版 DeepLabV3+"
            else:
                model = get_enhanced_deeplabv3_plus(
                    num_classes=self.num_classes,
                    backbone=self.backbone,
                    pretrained=True,
                    output_stride=self.output_stride,
                    use_panet=self.use_panet,
                    use_attention_aspp=self.use_attention_aspp
                ).to(self.device)
                model.eval()
                model_type = "增强版 DeepLabV3+ (预训练骨干)"
        else:
            if self._model_path and os.path.exists(self._model_path):
                model = load_pretrained_model(
                    model_path=self._model_path,
                    num_classes=self.num_classes,
                    backbone=self.backbone,
                    output_stride=self.output_stride,
                    device=self.device
                )
                model_type = "原版 DeepLabV3+"
            else:
                model = get_deeplabv3_plus(
                    num_classes=self.num_classes,
                    backbone=self.backbone,
                    pretrained=False,
                    output_stride=self.output_stride
                ).to(self.device)
                model.eval()
                model_type = "原版 DeepLabV3+"
        
        return model, model_type
    
    def _load_model(self):
        with self._lock:
            if self._model_loaded and self._model is not None:
                return
            
            if self._use_model_cache:
                cache_key = self._compute_cache_key()
                cache = ModelCache()
                cached_model = cache.get(cache_key)
                
                if cached_model is not None:
                    self._model = cached_model
                    self._model_loaded = True
                    self._model_cache_key = cache_key
                    print(f"[*] 模型已从缓存加载")
                    return
            
            model, model_type = self._create_model()
            self._model = model
            self._model_loaded = True
            
            if self._use_model_cache:
                cache_key = self._compute_cache_key()
                cache = ModelCache()
                cache.put(cache_key, model)
                self._model_cache_key = cache_key
            
            print(f"[*] 模型已加载: {self._model_path or '默认模型'}")
            print(f"    类型: {model_type}")
            print(f"    骨干网络: {self.backbone}")
            print(f"    设备: {self.device}")
            if self.use_enhanced_model:
                print(f"    PANet特征金字塔: {'启用' if self.use_panet else '禁用'}")
                print(f"    ASPP注意力门控: {'启用' if self.use_attention_aspp else '禁用'}")
    
    @property
    def model(self):
        if not self._model_loaded:
            self._load_model()
        return self._model
    
    def release(self) -> None:
        with self._lock:
            if self._model_cache_key and self._use_model_cache:
                cache = ModelCache()
                cache.remove(self._model_cache_key)
                self._model_cache_key = None
            
            if self._model is not None:
                _release_model_resources(self._model)
                self._model = None
            
            self._model_loaded = False
            print("[*] 模型资源已释放")
    
    def is_model_loaded(self) -> bool:
        return self._model_loaded and self._model is not None
    
    def detect_single_image(
        self,
        image_path: str,
        threshold: float = 0.5,
        save_result: bool = True,
        save_to_database: bool = True
    ) -> Dict:
        image = self.preprocessor.load_image(image_path)
        original_size = (image.shape[0], image.shape[1])
        
        tensor, _ = self.preprocessor.preprocess(image)
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            output = self.model(tensor)['out']
        
        mask = tensor_to_mask(output, threshold)
        processed_mask = self.postprocessor.process_mask(mask, original_size)
        
        defects = self.postprocessor.find_defects(processed_mask)
        defect_ratio = self.postprocessor.calculate_defect_ratio(processed_mask)
        
        result_image = self._visualize_result(
            image.copy(),
            processed_mask,
            defects
        )
        
        image_name = os.path.basename(image_path)
        result_image_path = None
        
        if save_result:
            result_image_path = self._save_result_image(
                result_image,
                image_name
            )
        
        detection_id = None
        if save_to_database:
            detection_id = self.database.save_detection_record(
                image_name=image_name,
                image_path=image_path,
                image_size=original_size,
                defects=defects,
                defect_ratio=defect_ratio,
                model_used=f'DeepLabV3+_{self.backbone}',
                result_image_path=result_image_path
            )
        
        return {
            'image_path': image_path,
            'image_name': image_name,
            'original_size': original_size,
            'mask': processed_mask,
            'defects': defects,
            'defect_ratio': defect_ratio,
            'total_defect_area': sum(d['area'] for d in defects) if defects else 0,
            'result_image': result_image,
            'result_image_path': result_image_path,
            'detection_id': detection_id
        }
    
    def detect_batch(
        self,
        image_paths: List[str],
        threshold: float = 0.5,
        save_results: bool = True,
        save_to_database: bool = True
    ) -> List[Dict]:
        results = []
        for image_path in image_paths:
            try:
                result = self.detect_single_image(
                    image_path=image_path,
                    threshold=threshold,
                    save_result=save_results,
                    save_to_database=save_to_database
                )
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'success': False
                })
        
        return results
    
    def detect_from_directory(
        self,
        directory_path: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'),
        threshold: float = 0.5,
        save_results: bool = True,
        save_to_database: bool = True
    ) -> List[Dict]:
        if not os.path.exists(directory_path):
            raise ValueError(f"目录不存在: {directory_path}")
        
        image_paths = []
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(extensions):
                image_paths.append(os.path.join(directory_path, filename))
        
        if not image_paths:
            return []
        
        return self.detect_batch(
            image_paths=image_paths,
            threshold=threshold,
            save_results=save_results,
            save_to_database=save_to_database
        )
    
    def _visualize_result(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        defects: List[Dict]
    ) -> np.ndarray:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        mask_colored = np.zeros_like(image)
        mask_colored[mask > 0] = self.defect_color
        
        alpha = 0.5
        cv2.addWeighted(mask_colored, alpha, image, 1 - alpha, 0, image)
        
        for defect in defects:
            x1, y1, x2, y2 = defect['bbox']
            cv2.rectangle(image, (x1, y1), (x2, y2), self.border_color, self.border_thickness)
            
            if VISUALIZATION_CONFIG['show_area_info']:
                area = defect['area']
                text = f'Area: {area}'
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                font_thickness = 1
                text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
                
                text_x = x1
                text_y = y1 - 5 if y1 - 5 > 15 else y2 + 15
                
                cv2.putText(
                    image,
                    text,
                    (text_x, text_y),
                    font,
                    font_scale,
                    self.border_color,
                    font_thickness
                )
        
        return image
    
    def _save_result_image(
        self,
        image: np.ndarray,
        original_name: str
    ) -> str:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name, ext = os.path.splitext(original_name)
        result_filename = f'{name}_result_{timestamp}{ext}'
        result_path = os.path.join(PATHS['results_dir'], result_filename)
        
        cv2.imwrite(result_path, image)
        
        return result_path
    
    def get_history_records(
        self,
        limit: Optional[int] = None,
        offset: int = 0
    ) -> List[Dict]:
        return self.database.get_all_detection_records(limit=limit, offset=offset)
    
    def search_history(
        self,
        image_name: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        has_defects: Optional[bool] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        return self.database.search_detection_records(
            image_name=image_name,
            start_time=start_time,
            end_time=end_time,
            has_defects=has_defects,
            limit=limit
        )
    
    def get_detection_detail(self, detection_id: int) -> Optional[Dict]:
        return self.database.get_detection_record(detection_id)
    
    def get_statistics(self) -> Dict:
        return self.database.get_statistics()
    
    def generate_report(
        self,
        detection_id: int,
        output_path: Optional[str] = None
    ) -> str:
        record = self.database.get_detection_record(detection_id)
        
        if record is None:
            raise ValueError(f"检测记录不存在: {detection_id}")
        
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = os.path.join(
                PATHS['results_dir'],
                f'report_{detection_id}_{timestamp}.txt'
            )
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('=' * 60 + '\n')
            f.write('铁质材料缺陷检测报告\n')
            f.write('=' * 60 + '\n\n')
            
            f.write('【基本信息】\n')
            f.write(f'  检测ID: {record["id"]}\n')
            f.write(f'  图像名称: {record["image_name"]}\n')
            f.write(f'  图像路径: {record["image_path"]}\n')
            f.write(f'  图像尺寸: {record["image_width"]} x {record["image_height"]}\n')
            f.write(f'  检测时间: {record["detection_time"]}\n')
            f.write(f'  使用模型: {record["model_used"]}\n\n')
            
            f.write('【检测结果】\n')
            f.write(f'  缺陷总数: {record["total_defects"]} 个\n')
            f.write(f'  总缺陷面积: {record["total_defect_area"]} 像素\n')
            f.write(f'  缺陷占比: {record["defect_ratio"]:.4%}\n\n')
            
            if record['defects']:
                f.write('【缺陷详情】\n')
                for i, defect in enumerate(record['defects'], 1):
                    f.write(f'\n  缺陷 {i}:\n')
                    f.write(f'    - 面积: {defect["area"]} 像素\n')
                    f.write(f'    - 位置: ({defect["x"]}, {defect["y"]})\n')
                    f.write(f'    - 尺寸: {defect["width"]} x {defect["height"]}\n')
                    f.write(f'    - 中心点: ({defect["center_x"]:.2f}, {defect["center_y"]:.2f})\n')
                    f.write(f'    - 边界框: ({defect["bbox"][0]}, {defect["bbox"][1]}) - ({defect["bbox"][2]}, {defect["bbox"][3]})\n')
            
            if record['notes']:
                f.write('\n【备注】\n')
                f.write(f'  {record["notes"]}\n')
            
            f.write('\n' + '=' * 60 + '\n')
            f.write('报告生成完毕\n')
            f.write('=' * 60 + '\n')
        
        return output_path
    
    @classmethod
    def get_global_instance(cls) -> 'DefectDetector':
        with cls._global_lock:
            if cls._global_instance is None:
                cls._global_instance = cls()
            return cls._global_instance
    
    @classmethod
    def clear_global_instance(cls) -> None:
        with cls._global_lock:
            if cls._global_instance is not None:
                cls._global_instance.release()
                cls._global_instance = None


def clear_model_cache() -> None:
    cache = ModelCache()
    cache.clear()
    print("[*] 所有缓存的模型已清理")


def get_model_cache_info() -> Dict[str, int]:
    cache = ModelCache()
    return cache.get_cache_info()

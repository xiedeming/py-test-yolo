"""
数据集管理模块
"""
from pathlib import Path
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
import logging
import cv2

from .annotation import ImageAnnotation, Annotation, BBox
from .formats.yolo_format import YOLOFormatHandler

if TYPE_CHECKING:
    from .dataset_loader import DatasetLoadWorker

logger = logging.getLogger(__name__)


@dataclass
class DatasetStats:
    """数据集统计信息"""
    total_images: int = 0
    annotated_images: int = 0
    total_annotations: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)
    avg_annotations_per_image: float = 0.0


class DatasetManager:
    """数据集管理器"""

    SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}

    def __init__(self, dataset_path: Path = None):
        self.dataset_path: Optional[Path] = Path(dataset_path) if dataset_path else None
        self.images_dir: Optional[Path] = None
        self.labels_dir: Optional[Path] = None
        self.classes_file: Optional[Path] = None

        self.classes: List[str] = []
        self.class_id_map: Dict[str, int] = {}
        self.image_annotations: Dict[str, ImageAnnotation] = {}
        self.current_index: int = 0

        # 异步加载器引用
        self._loader: Optional['DatasetLoadWorker'] = None

    def set_dataset_path(self, dataset_path: Path) -> None:
        """设置数据集路径"""
        self.dataset_path = Path(dataset_path)
        self.images_dir = self.dataset_path / 'images'
        self.labels_dir = self.dataset_path / 'labels'
        self.classes_file = self.dataset_path / 'classes.txt'

    def load(self, dataset_path: Path = None) -> bool:
        """
        加载数据集

        Args:
            dataset_path: 数据集路径（可选，如果已设置则无需传入）

        Returns:
            是否加载成功
        """
        if dataset_path:
            self.set_dataset_path(dataset_path)

        if not self.dataset_path:
            logger.error("数据集路径未设置")
            return False

        try:
            # 创建目录结构
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self.labels_dir.mkdir(parents=True, exist_ok=True)

            # 加载类别
            self._load_classes()

            # 扫描图片
            self._scan_images()

            self.current_index = 0

            logger.info(f"数据集加载完成: {len(self.image_annotations)} 张图片, {len(self.classes)} 个类别")
            return True

        except Exception as e:
            logger.error(f"数据集加载失败: {e}")
            return False

    def load_async(self, progress_callback=None, finished_callback=None) -> 'DatasetLoadWorker':
        """
        异步加载数据集

        Args:
            progress_callback: 进度回调函数 (current, total, filename)
            finished_callback: 完成回调函数 (success, total_count)

        Returns:
            加载工作线程对象
        """
        from .dataset_loader import DatasetLoadWorker

        # 确保目录存在
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)

        # 加载类别 (快速操作，保持同步)
        self._load_classes()

        # 清空现有数据
        self.image_annotations.clear()

        self._loader = DatasetLoadWorker(
            self.images_dir,
            self.labels_dir,
            self.classes
        )

        # 连接信号
        if progress_callback:
            self._loader.progress_updated.connect(progress_callback)

        if finished_callback:
            self._loader.loading_finished.connect(finished_callback)

        # 图片加载完成时添加到字典
        self._loader.image_loaded.connect(self._on_image_loaded)

        self._loader.start()
        return self._loader

    def _on_image_loaded(self, image_name: str, annotation: ImageAnnotation):
        """单张图片加载完成的处理"""
        self.image_annotations[image_name] = annotation

    def cancel_loading(self):
        """取消正在进行的加载"""
        if self._loader and self._loader.isRunning():
            self._loader.cancel()
            self._loader.wait()

    def is_loading(self) -> bool:
        """检查是否正在加载"""
        return self._loader is not None and self._loader.isRunning()

    def _load_classes(self) -> None:
        """加载类别列表"""
        self.classes = YOLOFormatHandler.parse_classes(self.classes_file)
        self.class_id_map = {name: i for i, name in enumerate(self.classes)}
        logger.debug(f"加载类别: {self.classes}")

    def _scan_images(self) -> None:
        """扫描图片目录 - 使用快速尺寸获取"""
        self.image_annotations.clear()

        for img_file in sorted(self.images_dir.iterdir()):
            if img_file.suffix.lower() not in self.SUPPORTED_IMAGE_EXTENSIONS:
                continue

            # 快速获取图片尺寸
            width, height = self._get_image_size_fast(img_file)

            if width is None or height is None:
                logger.warning(f"无法读取图片: {img_file}")
                continue

            # 创建图片标注对象
            image_annotation = ImageAnnotation(
                image_path=img_file,
                image_width=width,
                image_height=height
            )

            # 加载对应的标注文件
            label_file = self.labels_dir / (img_file.stem + '.txt')

            if label_file.exists():
                annotations = YOLOFormatHandler.load(
                    label_file,
                    width,
                    height,
                    self.classes
                )
                image_annotation.annotations = annotations

            self.image_annotations[img_file.name] = image_annotation

    def _get_image_size_fast(self, image_path: Path) -> Tuple[Optional[int], Optional[int]]:
        """
        快速获取图片尺寸 - 不读取完整图片数据

        Returns:
            (width, height) 或 (None, None)
        """
        # 方法1: 使用PIL (最高效，只读取文件头部)
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                return img.size  # (width, height)
        except ImportError:
            pass
        except Exception:
            pass

        # 方法2: 使用OpenCV
        try:
            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return img.shape[1], img.shape[0]
        except Exception:
            pass

        return None, None

    def save_classes(self) -> None:
        """保存类别文件"""
        YOLOFormatHandler.save_classes(self.classes_file, self.classes)
        self.class_id_map = {name: i for i, name in enumerate(self.classes)}

    def add_class(self, class_name: str) -> int:
        """
        添加新类别

        Args:
            class_name: 类别名称

        Returns:
            类别ID
        """
        if class_name in self.class_id_map:
            return self.class_id_map[class_name]

        class_id = len(self.classes)
        self.classes.append(class_name)
        self.class_id_map[class_name] = class_id
        self.save_classes()

        logger.info(f"添加类别: {class_name} (ID: {class_id})")
        return class_id

    def remove_class(self, class_name: str) -> bool:
        """
        移除类别（注意：这会影响现有标注）

        Args:
            class_name: 类别名称

        Returns:
            是否成功移除
        """
        if class_name not in self.class_id_map:
            return False

        class_id = self.class_id_map[class_name]
        self.classes.pop(class_id)
        self.save_classes()

        # 更新现有标注的类别ID
        for img_ann in self.image_annotations.values():
            for ann in img_ann.annotations:
                if ann.class_id == class_id:
                    img_ann.annotations.remove(ann)
                elif ann.class_id > class_id:
                    ann.class_id -= 1

        return True

    def rename_class(self, old_name: str, new_name: str) -> bool:
        """
        重命名类别

        Args:
            old_name: 旧类别名称
            new_name: 新类别名称

        Returns:
            是否成功重命名
        """
        if old_name not in self.class_id_map:
            return False

        class_id = self.class_id_map[old_name]
        self.classes[class_id] = new_name
        self.class_id_map = {name: i for i, name in enumerate(self.classes)}
        self.save_classes()

        # 更新标注中的类别名称
        for img_ann in self.image_annotations.values():
            for ann in img_ann.annotations:
                if ann.class_name == old_name:
                    ann.class_name = new_name

        return True

    def save_annotation(self, image_name: str) -> bool:
        """
        保存单张图片的标注

        Args:
            image_name: 图片文件名

        Returns:
            是否保存成功
        """
        if image_name not in self.image_annotations:
            return False

        annotation = self.image_annotations[image_name]
        label_file = self.labels_dir / (Path(image_name).stem + '.txt')

        try:
            YOLOFormatHandler.save(label_file, annotation.annotations)
            annotation.is_saved = True
            logger.debug(f"保存标注: {label_file}")
            return True
        except Exception as e:
            logger.error(f"保存标注失败: {e}")
            return False

    def save_all_annotations(self) -> int:
        """
        保存所有未保存的标注

        Returns:
            保存的文件数量
        """
        saved_count = 0
        for img_name, annotation in self.image_annotations.items():
            if not annotation.is_saved:
                if self.save_annotation(img_name):
                    saved_count += 1

        logger.info(f"保存了 {saved_count} 个标注文件")
        return saved_count

    def get_image_list(self) -> List[str]:
        """获取图片名称列表（已排序）"""
        return sorted(self.image_annotations.keys())

    def get_annotation(self, image_name: str) -> Optional[ImageAnnotation]:
        """获取指定图片的标注"""
        return self.image_annotations.get(image_name)

    def get_current_image(self) -> Optional[str]:
        """获取当前图片名称"""
        image_list = self.get_image_list()
        if 0 <= self.current_index < len(image_list):
            return image_list[self.current_index]
        return None

    def get_next_image(self) -> Optional[str]:
        """获取下一张图片名称"""
        image_list = self.get_image_list()
        if self.current_index < len(image_list) - 1:
            self.current_index += 1
            return image_list[self.current_index]
        return None

    def get_prev_image(self) -> Optional[str]:
        """获取上一张图片名称"""
        if self.current_index > 0:
            self.current_index -= 1
            image_list = self.get_image_list()
            return image_list[self.current_index]
        return None

    def set_current_index(self, index: int) -> Optional[str]:
        """设置当前图片索引"""
        image_list = self.get_image_list()
        if 0 <= index < len(image_list):
            self.current_index = index
            return image_list[index]
        return None

    def get_stats(self) -> DatasetStats:
        """获取数据集统计信息"""
        stats = DatasetStats()
        stats.total_images = len(self.image_annotations)

        for img_annotation in self.image_annotations.values():
            if img_annotation.annotations:
                stats.annotated_images += 1
                stats.total_annotations += len(img_annotation.annotations)

                for ann in img_annotation.annotations:
                    class_name = ann.class_name
                    stats.class_distribution[class_name] = \
                        stats.class_distribution.get(class_name, 0) + 1

        if stats.annotated_images > 0:
            stats.avg_annotations_per_image = \
                stats.total_annotations / stats.annotated_images

        return stats

    def has_unsaved_changes(self) -> bool:
        """检查是否有未保存的更改"""
        for annotation in self.image_annotations.values():
            if not annotation.is_saved:
                return True
        return False

    def get_unsaved_count(self) -> int:
        """获取未保存的图片数量"""
        count = 0
        for annotation in self.image_annotations.values():
            if not annotation.is_saved:
                count += 1
        return count

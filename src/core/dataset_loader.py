"""
数据集异步加载器
"""
from PyQt5.QtCore import QThread, pyqtSignal
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

from .annotation import ImageAnnotation
from .formats.yolo_format import YOLOFormatHandler

logger = logging.getLogger(__name__)


class DatasetLoadWorker(QThread):
    """数据集后台加载工作线程"""

    # 信号定义
    progress_updated = pyqtSignal(int, int, str)  # current, total, filename
    image_loaded = pyqtSignal(str, object)  # image_name, ImageAnnotation
    loading_finished = pyqtSignal(bool, int)  # success, total_count
    error_occurred = pyqtSignal(str)  # error_message

    SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}

    def __init__(self, images_dir: Path, labels_dir: Path, classes: List[str], parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.classes = classes
        self._is_cancelled = False

    def run(self):
        """执行加载任务"""
        try:
            # 第一阶段：快速扫描文件列表
            image_files = self._scan_image_files()
            total = len(image_files)

            if total == 0:
                self.loading_finished.emit(False, 0)
                return

            # 第二阶段：分批加载图片元数据
            loaded_count = 0
            for idx, img_file in enumerate(image_files):
                if self._is_cancelled:
                    self.loading_finished.emit(False, loaded_count)
                    return

                # 发送进度
                self.progress_updated.emit(idx + 1, total, img_file.name)

                # 快速获取图片尺寸 (不读取完整图片)
                width, height = self._get_image_size_fast(img_file)

                if width is None or height is None:
                    logger.warning(f"无法读取图片尺寸: {img_file}")
                    continue

                # 创建图片标注对象
                image_annotation = ImageAnnotation(
                    image_path=img_file,
                    image_width=width,
                    image_height=height
                )

                # 加载标注文件
                label_file = self.labels_dir / (img_file.stem + '.txt')
                if label_file.exists():
                    annotations = YOLOFormatHandler.load(
                        label_file, width, height, self.classes
                    )
                    image_annotation.annotations = annotations

                # 发送单张图片加载完成信号
                self.image_loaded.emit(img_file.name, image_annotation)
                loaded_count += 1

            self.loading_finished.emit(True, loaded_count)

        except Exception as e:
            logger.error(f"加载过程出错: {e}")
            self.error_occurred.emit(str(e))

    def _scan_image_files(self) -> List[Path]:
        """快速扫描图片文件列表"""
        image_files = []
        if not self.images_dir.exists():
            return image_files

        for img_file in sorted(self.images_dir.iterdir()):
            if img_file.suffix.lower() in self.SUPPORTED_IMAGE_EXTENSIONS:
                image_files.append(img_file)
        return image_files

    def _get_image_size_fast(self, image_path: Path) -> Tuple[Optional[int], Optional[int]]:
        """
        快速获取图片尺寸 - 不读取完整图片数据

        优先级: PIL > cv2.imdecode部分读取
        """
        # 方法1: 使用PIL (最高效，只读取文件头部)
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                return img.size  # (width, height)
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"PIL读取失败: {e}")

        # 方法2: 使用OpenCV部分读取 (只读取文件头部)
        try:
            import cv2
            # 读取文件头获取尺寸
            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
            if img is not None:
                return img.shape[1], img.shape[0]
        except Exception as e:
            logger.debug(f"OpenCV读取失败: {e}")

        return None, None

    def cancel(self):
        """取消加载"""
        self._is_cancelled = True

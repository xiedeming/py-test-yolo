"""
YOLO格式处理器
"""
from pathlib import Path
from typing import List
import logging

from .base import FormatHandler
from ..annotation import Annotation, BBox

logger = logging.getLogger(__name__)


class YOLOFormatHandler(FormatHandler):
    """YOLO txt格式处理器"""

    @classmethod
    def can_handle(cls, file_path: Path) -> bool:
        """检查是否为YOLO格式文件"""
        return file_path.suffix.lower() == '.txt'

    @classmethod
    def load(cls, file_path: Path, img_width: int, img_height: int,
             classes: List[str]) -> List[Annotation]:
        """
        解析YOLO标注文件

        Args:
            file_path: 标注文件路径
            img_width: 图片宽度
            img_height: 图片高度
            classes: 类别列表

        Returns:
            Annotation列表
        """
        annotations = []

        if not file_path.exists():
            return annotations

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                try:
                    parts = line.split()
                    if len(parts) != 5:
                        logger.warning(f"标注格式错误 {file_path}:{line_num}: {line}")
                        continue

                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    # 创建BBox
                    bbox = BBox.from_yolo(
                        (x_center, y_center, width, height),
                        img_width, img_height
                    )

                    # 获取类别名称
                    class_name = classes[class_id] if class_id < len(classes) else f"class_{class_id}"

                    annotation = Annotation(
                        class_id=class_id,
                        class_name=class_name,
                        bbox=bbox,
                        is_manual=True
                    )
                    annotations.append(annotation)

                except (ValueError, IndexError) as e:
                    logger.warning(f"解析标注行失败 {file_path}:{line_num}: {e}")

        return annotations

    @classmethod
    def save(cls, file_path: Path, annotations: List[Annotation]) -> None:
        """
        写入YOLO标注文件

        Args:
            file_path: 标注文件路径
            annotations: 标注列表
        """
        # 确保目录存在
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, 'w', encoding='utf-8') as f:
            for ann in annotations:
                f.write(ann.to_yolo_line() + '\n')

    @classmethod
    def get_file_extension(cls) -> str:
        return ".txt"

    @staticmethod
    def parse_classes(classes_file: Path) -> List[str]:
        """
        解析类别文件

        Args:
            classes_file: classes.txt文件路径

        Returns:
            类别名称列表
        """
        if not classes_file.exists():
            return []

        classes = []
        with open(classes_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    classes.append(line)

        return classes

    @staticmethod
    def save_classes(classes_file: Path, classes: List[str]) -> None:
        """
        保存类别文件

        Args:
            classes_file: classes.txt文件路径
            classes: 类别名称列表
        """
        classes_file.parent.mkdir(parents=True, exist_ok=True)

        with open(classes_file, 'w', encoding='utf-8') as f:
            for class_name in classes:
                f.write(class_name + '\n')

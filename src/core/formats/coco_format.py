"""
COCO JSON格式处理器
"""
import json
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import logging

from .base import FormatHandler
from ..annotation import Annotation, BBox

logger = logging.getLogger(__name__)


class COCOFormatHandler(FormatHandler):
    """COCO JSON格式处理器"""

    @classmethod
    def can_handle(cls, file_path: Path) -> bool:
        """检查是否为COCO格式文件"""
        return file_path.suffix.lower() == '.json'

    @classmethod
    def load(cls, file_path: Path, img_width: int, img_height: int,
             classes: List[str]) -> List[Annotation]:
        """
        从COCO格式文件加载标注

        注意：COCO格式通常包含整个数据集，此处只加载匹配图像尺寸的标注

        Args:
            file_path: COCO JSON文件路径
            img_width: 图像宽度
            img_height: 图像高度
            classes: 类别列表

        Returns:
            标注列表
        """
        annotations = []

        if not file_path.exists():
            return annotations

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                coco_data = json.load(f)

            # 构建类别映射
            categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}

            # 加载标注
            for ann in coco_data.get('annotations', []):
                class_id = ann['category_id']
                class_name = categories.get(class_id, f"class_{class_id}")

                # COCO bbox格式: [x, y, width, height] (左上角坐标 + 宽高)
                x, y, w, h = ann['bbox']

                bbox = BBox(
                    x1=int(x), y1=int(y),
                    x2=int(x + w), y2=int(y + h),
                    img_width=img_width, img_height=img_height
                )

                annotation = Annotation(
                    class_id=class_id,
                    class_name=class_name,
                    bbox=bbox,
                    is_manual=True
                )
                annotations.append(annotation)

        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"解析COCO文件失败 {file_path}: {e}")

        return annotations

    @classmethod
    def save(cls, file_path: Path, annotations: List[Annotation]) -> None:
        """
        保存为COCO格式（单图像标注，不完整数据集格式）

        Args:
            file_path: 输出文件路径
            annotations: 标注列表
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)

        coco_data = {
            "info": {
                "description": "YOLO Annotation Tool Export",
                "version": "1.0",
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "licenses": [],
            "images": [],
            "categories": [],
            "annotations": []
        }

        # 收集类别
        categories = {}
        for ann in annotations:
            if ann.class_id not in categories:
                categories[ann.class_id] = ann.class_name

        # 添加类别
        for class_id, class_name in sorted(categories.items()):
            coco_data['categories'].append({
                "id": class_id,
                "name": class_name,
                "supercategory": ""
            })

        # 添加标注
        for idx, ann in enumerate(annotations):
            bbox = ann.bbox
            # COCO格式: [x, y, width, height]
            coco_bbox = [bbox.x1, bbox.y1, bbox.width, bbox.height]

            coco_data['annotations'].append({
                "id": idx,
                "image_id": 1,
                "category_id": ann.class_id,
                "bbox": coco_bbox,
                "area": bbox.area,
                "iscrowd": 0
            })

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)

    @classmethod
    def export_dataset(cls, output_path: Path, dataset_manager) -> None:
        """
        导出完整数据集为COCO格式

        Args:
            output_path: 输出JSON文件路径
            dataset_manager: DatasetManager实例
        """
        coco_data = {
            "info": {
                "description": "YOLO Annotation Tool Export",
                "version": "1.0",
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "licenses": [],
            "images": [],
            "categories": [],
            "annotations": []
        }

        # 添加类别
        for idx, class_name in enumerate(dataset_manager.classes):
            coco_data['categories'].append({
                "id": idx,
                "name": class_name,
                "supercategory": ""
            })

        # 添加图像和标注
        ann_id = 0
        for img_idx, (img_name, img_ann) in enumerate(dataset_manager.image_annotations.items()):
            # 添加图像信息
            coco_data['images'].append({
                "id": img_idx + 1,
                "file_name": img_name,
                "width": img_ann.image_width,
                "height": img_ann.image_height
            })

            # 添加标注
            for ann in img_ann.annotations:
                bbox = ann.bbox
                coco_data['annotations'].append({
                    "id": ann_id,
                    "image_id": img_idx + 1,
                    "category_id": ann.class_id,
                    "bbox": [bbox.x1, bbox.y1, bbox.width, bbox.height],
                    "area": bbox.area,
                    "iscrowd": 0
                })
                ann_id += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)

    @classmethod
    def get_file_extension(cls) -> str:
        return ".json"

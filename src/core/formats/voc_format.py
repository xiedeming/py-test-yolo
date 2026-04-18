"""
Pascal VOC XML格式处理器
"""
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from typing import List
import logging

from .base import FormatHandler
from ..annotation import Annotation, BBox

logger = logging.getLogger(__name__)


class VOCFormatHandler(FormatHandler):
    """Pascal VOC XML格式处理器"""

    @classmethod
    def can_handle(cls, file_path: Path) -> bool:
        """检查是否为VOC格式文件"""
        return file_path.suffix.lower() == '.xml'

    @classmethod
    def load(cls, file_path: Path, img_width: int, img_height: int,
             classes: List[str]) -> List[Annotation]:
        """
        从VOC XML文件加载标注

        Args:
            file_path: XML文件路径
            img_width: 图像宽度（备用）
            img_height: 图像高度（备用）
            classes: 类别列表

        Returns:
            标注列表
        """
        annotations = []

        if not file_path.exists():
            return annotations

        try:
            tree = ET.parse(file_path)
            root = tree.getroot()

            # 获取图像尺寸
            size = root.find('size')
            if size is not None:
                width_elem = size.find('width')
                height_elem = size.find('height')
                if width_elem is not None and height_elem is not None:
                    img_width = int(width_elem.text)
                    img_height = int(height_elem.text)

            # 解析所有对象
            for obj in root.findall('object'):
                name_elem = obj.find('name')
                if name_elem is None:
                    continue

                class_name = name_elem.text

                # 查找或创建类别ID
                try:
                    class_id = classes.index(class_name)
                except ValueError:
                    class_id = len(classes)
                    classes.append(class_name)

                # 解析边界框
                bbox_elem = obj.find('bndbox')
                if bbox_elem is None:
                    continue

                xmin = int(bbox_elem.find('xmin').text)
                ymin = int(bbox_elem.find('ymin').text)
                xmax = int(bbox_elem.find('xmax').text)
                ymax = int(bbox_elem.find('ymax').text)

                bbox = BBox(
                    x1=xmin, y1=ymin, x2=xmax, y2=ymax,
                    img_width=img_width, img_height=img_height
                )

                annotation = Annotation(
                    class_id=class_id,
                    class_name=class_name,
                    bbox=bbox,
                    is_manual=True
                )
                annotations.append(annotation)

        except ET.ParseError as e:
            logger.error(f"解析VOC XML文件失败 {file_path}: {e}")

        return annotations

    @classmethod
    def save(cls, file_path: Path, annotations: List[Annotation],
             image_filename: str = "", img_width: int = 0, img_height: int = 0,
             img_depth: int = 3) -> None:
        """
        保存为VOC XML格式

        Args:
            file_path: 输出文件路径
            annotations: 标注列表
            image_filename: 图像文件名
            img_width: 图像宽度
            img_height: 图像高度
            img_depth: 图像通道数
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建根元素
        annotation_elem = ET.Element('annotation')

        # 添加文件夹和文件名
        folder = ET.SubElement(annotation_elem, 'folder')
        folder.text = file_path.parent.name

        filename = ET.SubElement(annotation_elem, 'filename')
        filename.text = image_filename or file_path.stem + '.jpg'

        # 添加路径
        path = ET.SubElement(annotation_elem, 'path')
        path.text = str(file_path)

        # 添加来源
        source = ET.SubElement(annotation_elem, 'source')
        database = ET.SubElement(source, 'database')
        database.text = 'YOLO Annotation Tool'

        # 添加尺寸
        size = ET.SubElement(annotation_elem, 'size')
        width = ET.SubElement(size, 'width')
        width.text = str(img_width)
        height = ET.SubElement(size, 'height')
        height.text = str(img_height)
        depth = ET.SubElement(size, 'depth')
        depth.text = str(img_depth)

        # 添加分段标志
        segmented = ET.SubElement(annotation_elem, 'segmented')
        segmented.text = '0'

        # 添加对象
        for ann in annotations:
            obj = ET.SubElement(annotation_elem, 'object')

            name = ET.SubElement(obj, 'name')
            name.text = ann.class_name

            pose = ET.SubElement(obj, 'pose')
            pose.text = 'Unspecified'

            truncated = ET.SubElement(obj, 'truncated')
            truncated.text = '0'

            difficult = ET.SubElement(obj, 'difficult')
            difficult.text = '0'

            bbox_elem = ET.SubElement(obj, 'bndbox')

            xmin = ET.SubElement(bbox_elem, 'xmin')
            xmin.text = str(ann.bbox.x1)

            ymin = ET.SubElement(bbox_elem, 'ymin')
            ymin.text = str(ann.bbox.y1)

            xmax = ET.SubElement(bbox_elem, 'xmax')
            xmax.text = str(ann.bbox.x2)

            ymax = ET.SubElement(bbox_elem, 'ymax')
            ymax.text = str(ann.bbox.y2)

        # 格式化并写入文件
        xml_str = minidom.parseString(ET.tostring(annotation_elem)).toprettyxml(indent="  ")

        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(xml_str)

    @classmethod
    def get_file_extension(cls) -> str:
        return ".xml"

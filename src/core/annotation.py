"""
标注数据结构
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from pathlib import Path


@dataclass
class BBox:
    """边界框 - 支持像素坐标和YOLO归一化坐标转换"""
    # 像素坐标
    x1: int  # 左上角x
    y1: int  # 左上角y
    x2: int  # 右下角x
    y2: int  # 右下角y

    # 关联的图像尺寸
    img_width: int = 0
    img_height: int = 0

    @property
    def width(self) -> int:
        """边界框宽度"""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """边界框高度"""
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[int, int]:
        """边界框中心点"""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        """边界框面积"""
        return self.width * self.height

    def to_yolo(self) -> Tuple[float, float, float, float]:
        """
        转换为YOLO归一化坐标

        Returns:
            (x_center, y_center, width, height) 归一化坐标
        """
        if self.img_width == 0 or self.img_height == 0:
            raise ValueError("Image dimensions not set")

        x_center = (self.x1 + self.x2) / 2 / self.img_width
        y_center = (self.y1 + self.y2) / 2 / self.img_height
        w = (self.x2 - self.x1) / self.img_width
        h = (self.y2 - self.y1) / self.img_height
        return (x_center, y_center, w, h)

    @classmethod
    def from_yolo(cls, yolo_coords: Tuple[float, float, float, float],
                  img_width: int, img_height: int) -> 'BBox':
        """
        从YOLO归一化坐标创建边界框

        Args:
            yolo_coords: (x_center, y_center, width, height) 归一化坐标
            img_width: 图像宽度
            img_height: 图像高度

        Returns:
            BBox对象
        """
        x_center, y_center, w, h = yolo_coords

        # 转换为像素坐标
        x1 = int((x_center - w/2) * img_width)
        y1 = int((y_center - h/2) * img_height)
        x2 = int((x_center + w/2) * img_width)
        y2 = int((y_center + h/2) * img_height)

        # 确保坐标在图像范围内
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width - 1))
        y2 = max(0, min(y2, img_height - 1))

        return cls(x1=x1, y1=y1, x2=x2, y2=y2,
                   img_width=img_width, img_height=img_height)

    def contains_point(self, x: int, y: int) -> bool:
        """检查点是否在框内"""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def iou(self, other: 'BBox') -> float:
        """
        计算与另一个边界框的IoU

        Args:
            other: 另一个边界框

        Returns:
            IoU值 (0-1)
        """
        # 计算交集
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)

        if ix2 < ix1 or iy2 < iy1:
            return 0.0

        intersection = (ix2 - ix1) * (iy2 - iy1)

        # 计算并集
        area1 = self.area
        area2 = other.area
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def copy(self) -> 'BBox':
        """创建副本"""
        return BBox(
            x1=self.x1, y1=self.y1, x2=self.x2, y2=self.y2,
            img_width=self.img_width, img_height=self.img_height
        )


@dataclass
class Annotation:
    """单个标注对象"""
    class_id: int
    class_name: str
    bbox: BBox
    confidence: float = 1.0  # 手动标注为1.0，自动标注为模型置信度
    is_manual: bool = True   # 是否为手动标注
    is_modified: bool = False  # 是否被修改过
    is_confirmed: bool = True  # 是否已确认（用于半自动标注流程）

    def to_yolo_line(self) -> str:
        """
        转换为YOLO标注行

        Returns:
            YOLO格式字符串: "class_id x_center y_center width height"
        """
        x_center, y_center, w, h = self.bbox.to_yolo()
        return f"{self.class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"

    def copy(self) -> 'Annotation':
        """创建副本"""
        return Annotation(
            class_id=self.class_id,
            class_name=self.class_name,
            bbox=self.bbox.copy(),
            confidence=self.confidence,
            is_manual=self.is_manual,
            is_modified=self.is_modified,
            is_confirmed=self.is_confirmed
        )


@dataclass
class ImageAnnotation:
    """单张图片的所有标注"""
    image_path: Path
    image_width: int
    image_height: int
    annotations: List[Annotation] = field(default_factory=list)
    is_saved: bool = True  # 是否已保存

    def get_annotation_by_class(self, class_id: int) -> List[Annotation]:
        """获取指定类别的所有标注"""
        return [a for a in self.annotations if a.class_id == class_id]

    def add_annotation(self, annotation: Annotation) -> None:
        """添加标注"""
        self.annotations.append(annotation)
        self.is_saved = False

    def remove_annotation(self, annotation: Annotation) -> bool:
        """
        移除标注

        Returns:
            是否成功移除
        """
        if annotation in self.annotations:
            self.annotations.remove(annotation)
            self.is_saved = False
            return True
        return False

    def clear_annotations(self) -> None:
        """清空所有标注"""
        self.annotations.clear()
        self.is_saved = False

    def get_annotation_at(self, x: int, y: int) -> Optional[Annotation]:
        """获取指定位置的标注（后添加的在上面）"""
        for ann in reversed(self.annotations):
            if ann.bbox.contains_point(x, y):
                return ann
        return None

    def copy_annotations(self) -> List[Annotation]:
        """创建标注列表的深拷贝"""
        return [ann.copy() for ann in self.annotations]

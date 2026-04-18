"""
格式处理器基类
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional
import logging

from ..annotation import Annotation

logger = logging.getLogger(__name__)


class FormatHandler(ABC):
    """标注格式处理器基类"""

    @classmethod
    @abstractmethod
    def can_handle(cls, file_path: Path) -> bool:
        """
        检查是否能处理该文件

        Args:
            file_path: 文件路径

        Returns:
            是否能处理
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, file_path: Path, img_width: int, img_height: int,
             classes: List[str]) -> List[Annotation]:
        """
        从文件加载标注

        Args:
            file_path: 标注文件路径
            img_width: 图像宽度
            img_height: 图像高度
            classes: 类别列表

        Returns:
            标注列表
        """
        pass

    @classmethod
    @abstractmethod
    def save(cls, file_path: Path, annotations: List[Annotation]) -> None:
        """
        保存标注到文件

        Args:
            file_path: 标注文件路径
            annotations: 标注列表
        """
        pass

    @classmethod
    def get_file_extension(cls) -> str:
        """获取文件扩展名"""
        return ""

"""
图片缓存管理器
"""
from pathlib import Path
from typing import Optional, Tuple
from collections import OrderedDict
import cv2
import logging

logger = logging.getLogger(__name__)


class ImageCache:
    """
    LRU图片缓存 - 避免重复加载

    使用最近最少使用(LRU)策略管理缓存
    """

    def __init__(self, max_size: int = 30):
        """
        Args:
            max_size: 最大缓存图片数量
        """
        self._cache: OrderedDict[str, Tuple[cv2.Mat, int, int]] = OrderedDict()
        self._max_size = max_size

    def get(self, image_path: Path) -> Optional[Tuple[cv2.Mat, int, int]]:
        """
        获取缓存的图片

        Returns:
            (image_data, width, height) 或 None
        """
        key = str(image_path)

        if key in self._cache:
            # 移动到末尾 (最近使用)
            self._cache.move_to_end(key)
            return self._cache[key]

        return None

    def put(self, image_path: Path, image: cv2.Mat, width: int, height: int) -> None:
        """添加图片到缓存"""
        key = str(image_path)

        # 如果已存在，更新并移动到末尾
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = (image, width, height)
            return

        # 检查是否需要淘汰
        while len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)  # 移除最旧的

        self._cache[key] = (image, width, height)

    def contains(self, image_path: Path) -> bool:
        """检查图片是否在缓存中"""
        return str(image_path) in self._cache

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()

    def remove(self, image_path: Path) -> bool:
        """移除指定图片"""
        key = str(image_path)
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def size(self) -> int:
        """获取缓存大小"""
        return len(self._cache)


# 全局缓存实例
_image_cache = ImageCache(max_size=30)


def get_image_cache() -> ImageCache:
    """获取全局图片缓存实例"""
    return _image_cache

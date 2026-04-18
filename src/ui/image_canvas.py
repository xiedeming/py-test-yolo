"""
图像画布 - 核心标注交互组件
"""
from PyQt5.QtWidgets import QWidget, QApplication, QMenu, QAction
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal, QSize
from PyQt5.QtGui import (
    QPainter, QPixmap, QPen, QColor, QFont,
    QBrush, QCursor, QImage
)
import cv2
import numpy as np
from typing import List, Optional, Tuple
from pathlib import Path

from ..core.annotation import Annotation, BBox
from ..core.image_cache import get_image_cache


class ImageCanvas(QWidget):
    """图像画布 - 支持缩放、平移、标注绑定"""

    # 信号定义
    annotation_created = pyqtSignal(Annotation)
    annotation_selected = pyqtSignal(object)  # Annotation or None
    annotation_modified = pyqtSignal(Annotation)
    annotation_deleted = pyqtSignal(Annotation)

    # 模式枚举
    MODE_SELECT = 'select'
    MODE_DRAW = 'draw'
    MODE_EDIT = 'edit'

    # 颜色配置
    COLORS = [
        QColor(255, 0, 0),      # 红
        QColor(0, 255, 0),      # 绿
        QColor(0, 0, 255),      # 蓝
        QColor(255, 255, 0),    # 黄
        QColor(255, 0, 255),    # 紫
        QColor(0, 255, 255),    # 青
        QColor(255, 128, 0),    # 橙
        QColor(128, 0, 255),    # 紫罗兰
        QColor(0, 128, 255),    # 天蓝
        QColor(255, 0, 128),    # 粉红
    ]

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

        # 图像状态
        self.pixmap: QPixmap = None
        self.image_path: Path = None
        self.image_size: Tuple[int, int] = (0, 0)  # (width, height)

        # 视图状态
        self.scale = 1.0
        self.offset = QPoint(0, 0)
        self.min_scale = 0.1
        self.max_scale = 10.0

        # 标注数据
        self.annotations: List[Annotation] = []
        self.selected_annotation: Optional[Annotation] = None
        self.hovered_annotation: Optional[Annotation] = None

        # 交互状态
        self.mode = self.MODE_SELECT
        self.is_drawing = False
        self.is_dragging = False
        self.is_resizing = False
        self.draw_start: QPoint = None
        self.draw_end: QPoint = None
        self.drag_start: QPoint = None
        self.resize_handle: str = None

        # 当前绘制类别
        self.current_class_id = 0
        self.current_class_name = "object"

        # 编辑手柄大小
        self.handle_size = 8

        # 初始化光标
        self._update_cursor()

    def set_image(self, image_path: Path) -> bool:
        """设置显示的图片 - 使用缓存"""
        self.image_path = Path(image_path)

        # 尝试从缓存获取
        cache = get_image_cache()
        cached = cache.get(image_path)

        if cached is not None:
            img, width, height = cached
            self.image_size = (width, height)
        else:
            # 缓存未命中，读取图片
            img = cv2.imread(str(image_path))
            if img is None:
                return False

            height, width = img.shape[:2]
            self.image_size = (width, height)

            # 存入缓存
            cache.put(image_path, img, width, height)

        # 转换为QPixmap
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        q_img = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.pixmap = QPixmap.fromImage(q_img)

        # 重置视图
        self.fit_to_window()
        self.update()

        return True

    def set_annotations(self, annotations: List[Annotation]) -> None:
        """设置标注列表"""
        self.annotations = annotations
        self.selected_annotation = None
        self.hovered_annotation = None
        self.update()

    def set_current_class(self, class_id: int, class_name: str) -> None:
        """设置当前绘制使用的类别"""
        self.current_class_id = class_id
        self.current_class_name = class_name

    # === 模式切换 ===

    def set_select_mode(self) -> None:
        self.mode = self.MODE_SELECT
        self._update_cursor()

    def set_draw_mode(self) -> None:
        self.mode = self.MODE_DRAW
        self._update_cursor()

    def set_edit_mode(self) -> None:
        self.mode = self.MODE_EDIT
        self._update_cursor()

    def _update_cursor(self) -> None:
        """更新鼠标光标"""
        if self.mode == self.MODE_DRAW:
            self.setCursor(Qt.CrossCursor)
        elif self.mode in [self.MODE_SELECT, self.MODE_EDIT]:
            self.setCursor(Qt.ArrowCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    # === 视图控制 ===

    def zoom_in(self) -> None:
        self.scale = min(self.scale * 1.2, self.max_scale)
        self.update()

    def zoom_out(self) -> None:
        self.scale = max(self.scale / 1.2, self.min_scale)
        self.update()

    def fit_to_window(self) -> None:
        """适应窗口大小"""
        if self.pixmap is None:
            return

        widget_size = self.size()
        pixmap_size = self.pixmap.size()

        scale_x = widget_size.width() / pixmap_size.width()
        scale_y = widget_size.height() / pixmap_size.height()
        self.scale = min(scale_x, scale_y) * 0.95

        self.offset = QPoint(0, 0)
        self.update()

    def actual_size(self) -> None:
        self.scale = 1.0
        self.update()

    # === 坐标转换 ===

    def widget_to_image(self, point: QPoint) -> QPoint:
        """控件坐标转图像坐标"""
        return QPoint(
            int((point.x() - self.offset.x()) / self.scale),
            int((point.y() - self.offset.y()) / self.scale)
        )

    def image_to_widget(self, point: QPoint) -> QPoint:
        """图像坐标转控件坐标"""
        return QPoint(
            int(point.x() * self.scale + self.offset.x()),
            int(point.y() * self.scale + self.offset.y())
        )

    # === 鼠标事件处理 ===

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._handle_left_click(event)
        elif event.button() == Qt.MiddleButton:
            self.is_dragging = True
            self.drag_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.RightButton:
            self._show_context_menu(event.pos())

    def mouseMoveEvent(self, event):
        if self.is_dragging:
            # 平移
            delta = event.pos() - self.drag_start
            self.offset += delta
            self.drag_start = event.pos()
            self.update()
        elif self.is_drawing:
            # 绘制中
            self.draw_end = self.widget_to_image(event.pos())
            self.update()
        elif self.is_resizing and self.selected_annotation:
            # 调整大小
            self._handle_resize(event.pos())
        elif self.mode in [self.MODE_SELECT, self.MODE_EDIT]:
            # 悬停检测
            self._update_hover(event.pos())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.is_drawing:
                self._finish_drawing()
        elif event.button() == Qt.MiddleButton:
            self.is_dragging = False
            self._update_cursor()

    def wheelEvent(self, event):
        """滚轮缩放"""
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def keyPressEvent(self, event):
        """键盘事件"""
        if event.key() == Qt.Key_Delete:
            if self.selected_annotation:
                self.annotation_deleted.emit(self.selected_annotation)
        elif event.key() == Qt.Key_Escape:
            self.selected_annotation = None
            self.is_drawing = False
            self.draw_start = None
            self.draw_end = None
            self.update()
        else:
            super().keyPressEvent(event)

    def _handle_left_click(self, event):
        """处理左键点击"""
        pos = self.widget_to_image(event.pos())

        if self.mode == self.MODE_DRAW:
            # 开始绘制
            self.is_drawing = True
            self.draw_start = pos
            self.draw_end = pos

        elif self.mode in [self.MODE_SELECT, self.MODE_EDIT]:
            # 检查是否点击了调整手柄
            if self.selected_annotation:
                handle = self._get_resize_handle(event.pos(), self.selected_annotation)
                if handle:
                    self.is_resizing = True
                    self.resize_handle = handle
                    return

            # 选择标注
            clicked = self._get_annotation_at(pos)
            self.selected_annotation = clicked
            self.annotation_selected.emit(clicked)
            self.update()

    def _show_context_menu(self, pos):
        """显示右键菜单"""
        if not self.selected_annotation:
            return

        menu = QMenu(self)

        delete_action = QAction("删除", self)
        delete_action.triggered.connect(lambda: self.annotation_deleted.emit(self.selected_annotation))
        menu.addAction(delete_action)

        menu.exec_(self.mapToGlobal(pos))

    def _handle_resize(self, widget_pos: QPoint):
        """处理调整大小"""
        if not self.selected_annotation or not self.resize_handle:
            return

        pos = self.widget_to_image(widget_pos)
        bbox = self.selected_annotation.bbox

        # 根据手柄类型调整边界框
        if 'l' in self.resize_handle:
            bbox.x1 = min(pos.x(), bbox.x2 - 10)
        if 'r' in self.resize_handle:
            bbox.x2 = max(pos.x(), bbox.x1 + 10)
        if 't' in self.resize_handle:
            bbox.y1 = min(pos.y(), bbox.y2 - 10)
        if 'b' in self.resize_handle:
            bbox.y2 = max(pos.y(), bbox.y1 + 10)

        self.selected_annotation.is_modified = True
        self.annotation_modified.emit(self.selected_annotation)
        self.update()

    def _finish_drawing(self):
        """完成绘制"""
        self.is_drawing = False

        if self.draw_start and self.draw_end:
            # 确保坐标顺序正确
            x1 = min(self.draw_start.x(), self.draw_end.x())
            y1 = min(self.draw_start.y(), self.draw_end.y())
            x2 = max(self.draw_start.x(), self.draw_end.x())
            y2 = max(self.draw_start.y(), self.draw_end.y())

            # 创建标注
            if x2 - x1 > 5 and y2 - y1 > 5:  # 最小尺寸检查
                bbox = BBox(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    img_width=self.image_size[0],
                    img_height=self.image_size[1]
                )
                annotation = Annotation(
                    class_id=self.current_class_id,
                    class_name=self.current_class_name,
                    bbox=bbox,
                    is_manual=True
                )
                self.annotation_created.emit(annotation)

        self.draw_start = None
        self.draw_end = None
        self.update()

    def _update_hover(self, widget_pos: QPoint):
        """更新悬停状态"""
        pos = self.widget_to_image(widget_pos)
        hovered = self._get_annotation_at(pos)

        if hovered != self.hovered_annotation:
            self.hovered_annotation = hovered
            self.update()

    def _get_annotation_at(self, pos: QPoint) -> Optional[Annotation]:
        """获取指定位置的标注"""
        for ann in reversed(self.annotations):  # 后绘制的在上层
            if ann.bbox.contains_point(pos.x(), pos.y()):
                return ann
        return None

    def _get_resize_handle(self, widget_pos: QPoint, annotation: Annotation) -> Optional[str]:
        """检查点击位置是否在调整手柄上"""
        bbox = annotation.bbox
        corners = {
            'tl': (bbox.x1, bbox.y1),
            'tr': (bbox.x2, bbox.y1),
            'bl': (bbox.x1, bbox.y2),
            'br': (bbox.x2, bbox.y2),
        }

        for name, (x, y) in corners.items():
            widget_corner = self.image_to_widget(QPoint(x, y))
            if (abs(widget_pos.x() - widget_corner.x()) < self.handle_size and
                abs(widget_pos.y() - widget_corner.y()) < self.handle_size):
                return name

        return None

    # === 绘制 ===

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.pixmap is None:
            painter.drawText(self.rect(), Qt.AlignCenter, "请打开数据集文件夹")
            return

        # 绘制图像
        scaled_pixmap = self.pixmap.scaled(
            self.pixmap.size() * self.scale,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        painter.drawPixmap(self.offset, scaled_pixmap)

        # 绘制标注
        for ann in self.annotations:
            self._draw_annotation(painter, ann)

        # 绘制当前绘制的矩形
        if self.is_drawing and self.draw_start and self.draw_end:
            self._draw_current_rect(painter)

    def _draw_annotation(self, painter: QPainter, annotation: Annotation):
        """绘制单个标注"""
        bbox = annotation.bbox

        # 选择颜色
        color = self.COLORS[annotation.class_id % len(self.COLORS)]

        # 设置状态
        is_selected = annotation == self.selected_annotation
        is_hovered = annotation == self.hovered_annotation

        # 线宽
        line_width = 2 if is_selected else 1
        if is_selected:
            color = color.lighter(120)

        # 绘制矩形
        pen = QPen(color, line_width)
        if is_hovered and not is_selected:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        top_left = self.image_to_widget(QPoint(bbox.x1, bbox.y1))
        bottom_right = self.image_to_widget(QPoint(bbox.x2, bbox.y2))
        rect = QRect(top_left, bottom_right)

        painter.drawRect(rect)

        # 绘制标签
        label = annotation.class_name
        if annotation.confidence < 1.0:
            label += f" {annotation.confidence:.2f}"

        # 未确认标记
        if not annotation.is_confirmed:
            label += " [*]"

        font = QFont("Arial", 9)
        fm = painter.fontMetrics()
        label_rect = fm.boundingRect(label)

        label_pos = rect.topLeft() - QPoint(0, label_rect.height() + 2)
        if label_pos.y() < 0:
            label_pos = rect.topLeft() + QPoint(0, label_rect.height() + 2)

        # 标签背景
        painter.fillRect(
            label_pos.x(), label_pos.y() - label_rect.height(),
            label_rect.width() + 4, label_rect.height() + 2,
            color
        )

        # 标签文字
        painter.setPen(Qt.white)
        painter.setFont(font)
        painter.drawText(label_pos, label)

        # 绘制调整手柄（选中时）
        if is_selected:
            self._draw_handles(painter, rect, color)

    def _draw_handles(self, painter: QPainter, rect: QRect, color: QColor):
        """绘制调整手柄"""
        handle_size = self.handle_size
        corners = [
            rect.topLeft(), rect.topRight(),
            rect.bottomLeft(), rect.bottomRight()
        ]

        painter.setBrush(QBrush(color))
        painter.setPen(QPen(Qt.white, 1))

        for corner in corners:
            painter.drawRect(
                corner.x() - handle_size // 2,
                corner.y() - handle_size // 2,
                handle_size, handle_size
            )

    def _draw_current_rect(self, painter: QPainter):
        """绘制当前正在绘制的矩形"""
        color = self.COLORS[self.current_class_id % len(self.COLORS)]
        pen = QPen(color, 2, Qt.DashLine)
        painter.setPen(pen)

        start = self.image_to_widget(self.draw_start)
        end = self.image_to_widget(self.draw_end)
        rect = QRect(start, end).normalized()

        painter.drawRect(rect)

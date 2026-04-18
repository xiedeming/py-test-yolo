"""
侧边栏组件 - 图片列表和类别列表
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QLineEdit, QFrame,
    QAbstractItemView, QMenu, QAction, QInputDialog, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QSize
from PyQt5.QtGui import QColor, QBrush, QFont
from typing import List, Optional
from pathlib import Path


class ImageListSidebar(QWidget):
    """图片列表侧边栏"""

    # 信号
    image_selected = pyqtSignal(str)  # 图片文件名

    # 颜色定义
    COLOR_ANNOTATED = QColor(200, 255, 200)  # 已标注 - 浅绿
    COLOR_UNSAVED = QColor(255, 255, 200)    # 未保存 - 浅黄
    COLOR_EMPTY = QColor(255, 255, 255)      # 未标注 - 白色

    def __init__(self, parent=None):
        super().__init__(parent)

        self._init_ui()
        self._image_count = 0
        self._annotated_count = 0

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 标题
        title = QLabel("图片列表")
        title.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(title)

        # 统计信息
        self.stats_label = QLabel("共 0 张图片")
        self.stats_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(self.stats_label)

        # 图片列表
        self.image_list = QListWidget()
        self.image_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.image_list.itemClicked.connect(self._on_item_clicked)
        self.image_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.image_list.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self.image_list)

        # 导航按钮
        nav_layout = QHBoxLayout()

        self.prev_btn = QPushButton("上一张 (A)")
        self.prev_btn.clicked.connect(self._prev_image)

        self.next_btn = QPushButton("下一张 (D)")
        self.next_btn.clicked.connect(self._next_image)

        nav_layout.addWidget(self.prev_btn)
        nav_layout.addWidget(self.next_btn)
        layout.addLayout(nav_layout)

        self.setMinimumWidth(180)
        self.setMaximumWidth(300)

    def set_images(self, image_names: List[str]) -> None:
        """设置图片列表 - 优化批量添加"""
        # 暂停UI更新以提升性能
        self.image_list.setUpdatesEnabled(False)
        self.image_list.clear()

        for name in image_names:
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            self.image_list.addItem(item)

        # 恢复UI更新
        self.image_list.setUpdatesEnabled(True)

        self._image_count = len(image_names)
        self._update_stats()

    def update_image_status(self, image_name: str, has_annotations: bool, is_saved: bool) -> None:
        """更新图片状态显示"""
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.data(Qt.UserRole) == image_name:
                if not has_annotations:
                    item.setBackground(QBrush(self.COLOR_EMPTY))
                elif not is_saved:
                    item.setBackground(QBrush(self.COLOR_UNSAVED))
                else:
                    item.setBackground(QBrush(self.COLOR_ANNOTATED))
                break

        self._update_stats()

    def set_current_image(self, image_name: str) -> None:
        """设置当前选中的图片"""
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.data(Qt.UserRole) == image_name:
                self.image_list.setCurrentItem(item)
                self.image_list.scrollToItem(item)
                break

    def _on_item_clicked(self, item: QListWidgetItem):
        """点击图片项"""
        image_name = item.data(Qt.UserRole)
        self.image_selected.emit(image_name)

    def _prev_image(self):
        """上一张图片"""
        current_row = self.image_list.currentRow()
        if current_row > 0:
            self.image_list.setCurrentRow(current_row - 1)
            item = self.image_list.currentItem()
            if item:
                self.image_selected.emit(item.data(Qt.UserRole))

    def _next_image(self):
        """下一张图片"""
        current_row = self.image_list.currentRow()
        if current_row < self.image_list.count() - 1:
            self.image_list.setCurrentRow(current_row + 1)
            item = self.image_list.currentItem()
            if item:
                self.image_selected.emit(item.data(Qt.UserRole))

    def _show_context_menu(self, pos):
        """显示右键菜单"""
        item = self.image_list.itemAt(pos)
        if not item:
            return

        menu = QMenu(self)

        open_folder = QAction("打开所在文件夹", self)
        # open_folder.triggered.connect(lambda: self._open_in_folder(item.data(Qt.UserRole)))
        menu.addAction(open_folder)

        menu.exec_(self.image_list.mapToGlobal(pos))

    def _update_stats(self):
        """更新统计信息"""
        annotated = 0
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            bg = item.background()
            if bg.color() != self.COLOR_EMPTY:
                annotated += 1

        self.stats_label.setText(f"共 {self._image_count} 张图片，{annotated} 张已标注")


class ClassSidebar(QWidget):
    """类别列表侧边栏"""

    # 信号
    class_selected = pyqtSignal(int, str)  # class_id, class_name
    class_added = pyqtSignal(str)
    class_removed = pyqtSignal(str)
    class_renamed = pyqtSignal(str, str)  # old_name, new_name

    # 颜色定义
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
        self._classes: List[str] = []
        self._current_class_id = 0

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # 标题
        title = QLabel("类别列表")
        title.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(title)

        # 统计信息
        self.stats_label = QLabel("共 0 个类别")
        self.stats_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(self.stats_label)

        # 类别列表
        self.class_list = QListWidget()
        self.class_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.class_list.itemClicked.connect(self._on_item_clicked)
        self.class_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.class_list.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self.class_list)

        # 添加类别
        add_layout = QHBoxLayout()

        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText("输入类别名称")
        self.class_input.returnPressed.connect(self._add_class)

        self.add_btn = QPushButton("添加")
        self.add_btn.clicked.connect(self._add_class)

        add_layout.addWidget(self.class_input)
        add_layout.addWidget(self.add_btn)
        layout.addLayout(add_layout)

        # 快捷键提示
        hint_label = QLabel("数字键 1-9 快速选择类别")
        hint_label.setStyleSheet("color: gray; font-size: 9px;")
        hint_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint_label)

        self.setMinimumWidth(150)
        self.setMaximumWidth(250)

    def set_classes(self, classes: List[str]) -> None:
        """设置类别列表"""
        self._classes = classes
        self.class_list.clear()

        for class_id, class_name in enumerate(classes):
            self._add_class_item(class_id, class_name)

        self._update_stats()

        # 默认选中第一个
        if self.class_list.count() > 0:
            self.class_list.setCurrentRow(0)
            self._current_class_id = 0

    def _add_class_item(self, class_id: int, class_name: str) -> None:
        """添加类别项"""
        item = QListWidgetItem(f"{class_id}: {class_name}")
        item.setData(Qt.UserRole, class_id)
        item.setData(Qt.UserRole + 1, class_name)

        # 设置颜色标记
        color = self.COLORS[class_id % len(self.COLORS)]
        item.setForeground(QBrush(color))

        self.class_list.addItem(item)

    def get_current_class(self) -> tuple:
        """获取当前选中的类别"""
        return (self._current_class_id,
                self._classes[self._current_class_id] if self._classes else "")

    def set_current_class(self, class_id: int) -> None:
        """设置当前选中的类别"""
        if 0 <= class_id < self.class_list.count():
            self.class_list.setCurrentRow(class_id)
            self._current_class_id = class_id

    def _on_item_clicked(self, item: QListWidgetItem):
        """点击类别项"""
        class_id = item.data(Qt.UserRole)
        class_name = item.data(Qt.UserRole + 1)
        self._current_class_id = class_id
        self.class_selected.emit(class_id, class_name)

    def _add_class(self):
        """添加新类别"""
        class_name = self.class_input.text().strip()
        if not class_name:
            return

        if class_name in self._classes:
            QMessageBox.warning(self, "警告", f"类别 '{class_name}' 已存在")
            return

        self._classes.append(class_name)
        class_id = len(self._classes) - 1

        self._add_class_item(class_id, class_name)
        self.class_input.clear()
        self._update_stats()

        self.class_added.emit(class_name)

    def _show_context_menu(self, pos):
        """显示右键菜单"""
        item = self.class_list.itemAt(pos)
        if not item:
            return

        class_id = item.data(Qt.UserRole)
        class_name = item.data(Qt.UserRole + 1)

        menu = QMenu(self)

        # 重命名
        rename_action = QAction("重命名", self)
        rename_action.triggered.connect(lambda: self._rename_class(class_id, class_name))
        menu.addAction(rename_action)

        # 删除
        delete_action = QAction("删除", self)
        delete_action.triggered.connect(lambda: self._delete_class(class_id, class_name))
        menu.addAction(delete_action)

        menu.exec_(self.class_list.mapToGlobal(pos))

    def _rename_class(self, class_id: int, old_name: str):
        """重命名类别"""
        new_name, ok = QInputDialog.getText(
            self, "重命名类别", "请输入新的类别名称:", text=old_name
        )

        if ok and new_name.strip():
            new_name = new_name.strip()
            if new_name != old_name:
                if new_name in self._classes:
                    QMessageBox.warning(self, "警告", f"类别 '{new_name}' 已存在")
                    return

                self._classes[class_id] = new_name
                item = self.class_list.item(class_id)
                item.setText(f"{class_id}: {new_name}")
                item.setData(Qt.UserRole + 1, new_name)

                self.class_renamed.emit(old_name, new_name)

    def _delete_class(self, class_id: int, class_name: str):
        """删除类别"""
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除类别 '{class_name}' 吗？\n这将删除所有使用该类别的标注。",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.class_list.takeItem(class_id)
            self._classes.pop(class_id)

            # 更新其他项的显示
            for i in range(self.class_list.count()):
                item = self.class_list.item(i)
                item.setText(f"{i}: {self._classes[i]}")
                item.setData(Qt.UserRole, i)

            self._update_stats()
            self.class_removed.emit(class_name)

    def _update_stats(self):
        """更新统计信息"""
        self.stats_label.setText(f"共 {len(self._classes)} 个类别")

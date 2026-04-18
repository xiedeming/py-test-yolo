"""
主窗口 - 整合所有UI组件
"""
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QStatusBar, QToolBar, QAction, QFileDialog,
    QMessageBox, QProgressBar, QLabel, QComboBox, QSpinBox,
    QShortcut, QApplication
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence, QIcon
from pathlib import Path
from typing import Optional
import logging
import cv2

from .image_canvas import ImageCanvas
from .sidebar import ImageListSidebar, ClassSidebar
from ..core.dataset import DatasetManager
from ..core.annotation import Annotation, BBox
from ..core.undo_redo import UndoRedoManager
from ..detection.detector import YOLODetector

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLO数据集标注工具")
        self.setMinimumSize(1280, 800)

        # 核心组件
        self.dataset_manager: Optional[DatasetManager] = None
        self.detector: Optional[YOLODetector] = None
        self.undo_manager = UndoRedoManager()

        # 当前状态
        self.current_image: str = None
        self.current_class_id: int = 0
        self.current_class_name: str = "object"

        # 初始化UI
        self._init_ui()
        self._init_shortcuts()
        self._init_statusbar()

        # 状态
        self.is_modified = False
        self._is_loading = False  # 加载状态标记

    def _init_ui(self):
        """初始化UI组件"""
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Horizontal)

        # 左侧：图片列表侧边栏
        self.image_list_sidebar = ImageListSidebar()
        self.image_list_sidebar.image_selected.connect(self._on_image_selected)
        splitter.addWidget(self.image_list_sidebar)

        # 中央：图像画布
        self.image_canvas = ImageCanvas()
        self.image_canvas.annotation_created.connect(self._on_annotation_created)
        self.image_canvas.annotation_selected.connect(self._on_annotation_selected)
        self.image_canvas.annotation_modified.connect(self._on_annotation_modified)
        self.image_canvas.annotation_deleted.connect(self._on_annotation_deleted)
        splitter.addWidget(self.image_canvas)

        # 右侧：类别侧边栏
        self.class_sidebar = ClassSidebar()
        self.class_sidebar.class_selected.connect(self._on_class_selected)
        self.class_sidebar.class_added.connect(self._on_class_added)
        splitter.addWidget(self.class_sidebar)

        # 设置分割比例
        splitter.setSizes([200, 800, 200])

        main_layout.addWidget(splitter)

        # 工具栏
        self._init_toolbar()

        # 菜单栏
        self._init_menubar()

    def _init_toolbar(self):
        """初始化工具栏"""
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        # 文件操作
        toolbar.addAction("打开文件夹", self._open_dataset_folder)
        toolbar.addAction("保存", self._save_current_annotation)
        toolbar.addSeparator()

        # 模式切换
        toolbar.addAction("选择(V)", self.image_canvas.set_select_mode)
        toolbar.addAction("绘制(B)", self.image_canvas.set_draw_mode)
        toolbar.addAction("编辑(E)", self.image_canvas.set_edit_mode)
        toolbar.addSeparator()

        # 模型操作
        toolbar.addAction("加载模型", self._load_model)
        self.conf_spin = QSpinBox()
        self.conf_spin.setRange(1, 99)
        self.conf_spin.setValue(50)
        self.conf_spin.setSuffix("%")
        self.conf_spin.setToolTip("检测置信度阈值")
        toolbar.addWidget(QLabel(" 置信度:"))
        toolbar.addWidget(self.conf_spin)
        toolbar.addAction("自动检测", self._run_auto_detection)
        toolbar.addSeparator()

        # 导航
        toolbar.addAction("上一张", self._prev_image)
        toolbar.addAction("下一张", self._next_image)
        toolbar.addSeparator()

        # 撤销/重做
        self.undo_action = toolbar.addAction("撤销", self._undo)
        self.undo_action.setEnabled(False)
        self.redo_action = toolbar.addAction("重做", self._redo)
        self.redo_action.setEnabled(False)

    def _init_menubar(self):
        """初始化菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")
        file_menu.addAction("打开数据集文件夹", self._open_dataset_folder, "Ctrl+O")
        file_menu.addAction("保存当前标注", self._save_current_annotation, "Ctrl+S")
        file_menu.addAction("保存所有标注", self._save_all_annotations, "Ctrl+Shift+S")
        file_menu.addSeparator()
        file_menu.addAction("导出为COCO格式", self._export_coco)
        file_menu.addAction("导出为VOC格式", self._export_voc)
        file_menu.addSeparator()
        file_menu.addAction("退出", self.close, "Ctrl+Q")

        # 编辑菜单
        edit_menu = menubar.addMenu("编辑(&E)")
        self.undo_menu_action = edit_menu.addAction("撤销", self._undo, "Ctrl+Z")
        self.redo_menu_action = edit_menu.addAction("重做", self._redo, "Ctrl+Y")
        self.undo_menu_action.setEnabled(False)
        self.redo_menu_action.setEnabled(False)
        edit_menu.addSeparator()
        edit_menu.addAction("删除选中标注", self._delete_selected_annotation, "Delete")
        edit_menu.addAction("清空当前标注", self._clear_current_annotations)

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")
        view_menu.addAction("放大", self.image_canvas.zoom_in, "Ctrl++")
        view_menu.addAction("缩小", self.image_canvas.zoom_out, "Ctrl+-")
        view_menu.addAction("适应窗口", self.image_canvas.fit_to_window, "Ctrl+0")
        view_menu.addAction("实际大小", self.image_canvas.actual_size, "Ctrl+1")

        # 标注菜单
        annotate_menu = menubar.addMenu("标注(&A)")
        annotate_menu.addAction("加载YOLO模型", self._load_model, "Ctrl+M")
        annotate_menu.addAction("自动检测当前图片", self._run_auto_detection, "Ctrl+D")
        annotate_menu.addAction("确认所有检测", self._confirm_all_detections)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        help_menu.addAction("快捷键", self._show_shortcuts, "F1")
        help_menu.addAction("关于", self._show_about)

    def _init_shortcuts(self):
        """初始化快捷键"""
        # 导航快捷键
        QShortcut(QKeySequence("A"), self, self._prev_image)
        QShortcut(QKeySequence("D"), self, self._next_image)

        # 类别选择快捷键 (数字键1-9)
        for i in range(1, 10):
            QShortcut(QKeySequence(str(i)), self,
                      lambda checked, idx=i-1: self._select_class_by_index(idx))

        # 工具切换
        QShortcut(QKeySequence("V"), self, self.image_canvas.set_select_mode)
        QShortcut(QKeySequence("B"), self, self.image_canvas.set_draw_mode)
        QShortcut(QKeySequence("E"), self, self.image_canvas.set_edit_mode)

    def _init_statusbar(self):
        """初始化状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        # 状态标签
        self.status_label = QLabel("就绪")
        self.statusbar.addWidget(self.status_label, 1)

        # 图片信息
        self.image_info_label = QLabel()
        self.statusbar.addPermanentWidget(self.image_info_label)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.statusbar.addPermanentWidget(self.progress_bar)

    # === 文件操作 ===

    def _open_dataset_folder(self):
        """打开数据集文件夹 - 使用异步加载"""
        folder = QFileDialog.getExistingDirectory(
            self, "选择数据集文件夹",
            "",
            QFileDialog.ShowDirsOnly
        )

        if not folder:
            return

        # 检查未保存的更改
        if self.dataset_manager and self.dataset_manager.has_unsaved_changes():
            reply = QMessageBox.question(
                self, "未保存的更改",
                "当前数据集有未保存的更改，是否保存？",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self._save_all_annotations()
            elif reply == QMessageBox.Cancel:
                return

        # 初始化数据集管理器
        self.dataset_manager = DatasetManager()
        self.dataset_manager.set_dataset_path(Path(folder))

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 不确定进度模式
        self.status_label.setText("正在扫描图片...")
        self._is_loading = True

        # 禁用UI交互
        self._set_ui_enabled(False)

        # 开始异步加载
        self.dataset_manager.load_async(
            progress_callback=self._on_load_progress,
            finished_callback=self._on_load_finished
        )

    def _on_load_progress(self, current: int, total: int, filename: str):
        """加载进度回调"""
        # 更新进度条
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)
        self.status_label.setText(f"正在加载: {filename} ({current}/{total})")

        # 每加载一定数量更新一次图片列表 (减少UI更新频率)
        if current % 10 == 1 or current == total:
            image_list = sorted(self.dataset_manager.image_annotations.keys())
            self.image_list_sidebar.set_images(image_list[:current])

    def _on_load_finished(self, success: bool, total_count: int):
        """加载完成回调"""
        self._is_loading = False
        self.progress_bar.setVisible(False)
        self._set_ui_enabled(True)

        if success:
            # 更新完整图片列表
            self.image_list_sidebar.set_images(self.dataset_manager.get_image_list())

            # 更新类别列表
            self.class_sidebar.set_classes(self.dataset_manager.classes)

            # 选择第一张图片
            image_list = self.dataset_manager.get_image_list()
            if image_list:
                self._on_image_selected(image_list[0])

            self.status_label.setText(f"已加载 {total_count} 张图片")
            self.undo_manager.clear()
        else:
            if total_count == 0:
                QMessageBox.warning(self, "加载失败", "未找到任何图片文件")
            else:
                QMessageBox.warning(self, "加载中断", f"加载过程中断，已加载 {total_count} 张图片")

    def _set_ui_enabled(self, enabled: bool):
        """设置UI交互状态"""
        self.image_list_sidebar.setEnabled(enabled)
        self.class_sidebar.setEnabled(enabled)
        self.image_canvas.setEnabled(enabled)

    def _save_current_annotation(self):
        """保存当前图片的标注"""
        if not self.dataset_manager or not self.current_image:
            return

        if self.dataset_manager.save_annotation(self.current_image):
            self.status_label.setText(f"已保存: {self.current_image}")
            self._update_image_status()
        else:
            QMessageBox.warning(self, "错误", "保存失败")

    def _save_all_annotations(self):
        """保存所有标注"""
        if not self.dataset_manager:
            return

        count = self.dataset_manager.save_all_annotations()
        self.status_label.setText(f"已保存 {count} 个标注文件")
        self._update_image_status()

    # === 导出功能 ===

    def _export_coco(self):
        """导出为COCO格式"""
        if not self.dataset_manager:
            QMessageBox.warning(self, "警告", "请先打开数据集")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出COCO格式", "annotations.json", "JSON文件 (*.json)"
        )

        if file_path:
            from ..core.formats.coco_format import COCOFormatHandler
            COCOFormatHandler.export_dataset(Path(file_path), self.dataset_manager)
            self.status_label.setText(f"已导出: {file_path}")

    def _export_voc(self):
        """导出为VOC格式"""
        if not self.dataset_manager:
            QMessageBox.warning(self, "警告", "请先打开数据集")
            return

        folder = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if folder:
            from ..core.formats.voc_format import VOCFormatHandler

            output_dir = Path(folder)
            for img_name, img_ann in self.dataset_manager.image_annotations.items():
                xml_path = output_dir / (Path(img_name).stem + '.xml')
                VOCFormatHandler.save(
                    xml_path, img_ann.annotations,
                    img_name, img_ann.image_width, img_ann.image_height
                )

            self.status_label.setText(f"已导出到: {folder}")

    # === 模型操作 ===

    def _load_model(self):
        """加载YOLO模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO模型文件",
            "",
            "PyTorch模型 (*.pt);;所有文件 (*)"
        )

        if not file_path:
            return

        try:
            self.status_label.setText("正在加载模型...")
            QApplication.processEvents()

            self.detector = YOLODetector(
                model_path=file_path,
                device='cuda',  # 自动检测是否可用CUDA
                conf_threshold=self.conf_spin.value() / 100.0
            )

            self.status_label.setText(f"已加载模型: {Path(file_path).name}")

            # 同步模型类别到数据集
            if self.dataset_manager:
                model_classes = list(self.detector.get_class_names().values())
                for class_name in model_classes:
                    if class_name not in self.dataset_manager.classes:
                        self.dataset_manager.add_class(class_name)

                self.class_sidebar.set_classes(self.dataset_manager.classes)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型失败: {e}")
            logger.error(f"加载模型失败: {e}")

    def _run_auto_detection(self):
        """运行自动检测"""
        if not self.detector:
            QMessageBox.warning(self, "警告", "请先加载YOLO模型")
            return

        if not self.dataset_manager or not self.current_image:
            QMessageBox.warning(self, "警告", "请先打开数据集并选择图片")
            return

        # 获取当前图片
        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if not img_ann:
            return

        # 保存当前状态用于撤销
        self.undo_manager.save_state(img_ann.copy_annotations(), "自动检测")

        # 读取图片
        img = cv2.imread(str(img_ann.image_path))
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片")
            return

        # 执行检测
        self.status_label.setText("正在检测...")
        QApplication.processEvents()

        result = self.detector.predict(
            img,
            conf=self.conf_spin.value() / 100.0
        )

        # 创建标注
        new_annotations = []
        for det in result.detections:
            bbox = BBox(
                x1=det.bbox[0], y1=det.bbox[1],
                x2=det.bbox[2], y2=det.bbox[3],
                img_width=img_ann.image_width,
                img_height=img_ann.image_height
            )

            # 查找或创建类别
            class_id = det.class_id
            class_name = det.class_name

            if class_name not in self.dataset_manager.class_id_map:
                class_id = self.dataset_manager.add_class(class_name)
                self.class_sidebar.set_classes(self.dataset_manager.classes)
            else:
                class_id = self.dataset_manager.class_id_map[class_name]

            annotation = Annotation(
                class_id=class_id,
                class_name=class_name,
                bbox=bbox,
                confidence=det.confidence,
                is_manual=False,
                is_confirmed=False  # 标记为未确认
            )
            new_annotations.append(annotation)

        # 更新标注
        img_ann.annotations = new_annotations
        img_ann.is_saved = False

        # 更新画布
        self.image_canvas.set_annotations(img_ann.annotations)

        self.status_label.setText(f"检测到 {len(new_annotations)} 个目标")
        self._update_undo_redo_state()
        self._update_image_status()

    def _confirm_all_detections(self):
        """确认所有检测结果"""
        if not self.dataset_manager or not self.current_image:
            return

        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if not img_ann:
            return

        for ann in img_ann.annotations:
            ann.is_confirmed = True

        self.image_canvas.update()
        self.status_label.setText("已确认所有检测")

    # === 导航 ===

    def _prev_image(self):
        """上一张图片"""
        if not self.dataset_manager:
            return

        image_name = self.dataset_manager.get_prev_image()
        if image_name:
            self._on_image_selected(image_name)

    def _next_image(self):
        """下一张图片"""
        if not self.dataset_manager:
            return

        image_name = self.dataset_manager.get_next_image()
        if image_name:
            self._on_image_selected(image_name)

    # === 撤销/重做 ===

    def _undo(self):
        """撤销"""
        if not self.undo_manager.can_undo():
            return

        annotations = self.undo_manager.undo()
        if annotations is not None and self.dataset_manager and self.current_image:
            img_ann = self.dataset_manager.get_annotation(self.current_image)
            if img_ann:
                img_ann.annotations = annotations
                img_ann.is_saved = False
                self.image_canvas.set_annotations(annotations)
                self._update_undo_redo_state()

    def _redo(self):
        """重做"""
        if not self.undo_manager.can_redo():
            return

        annotations = self.undo_manager.redo()
        if annotations is not None and self.dataset_manager and self.current_image:
            img_ann = self.dataset_manager.get_annotation(self.current_image)
            if img_ann:
                img_ann.annotations = annotations
                img_ann.is_saved = False
                self.image_canvas.set_annotations(annotations)
                self._update_undo_redo_state()

    def _update_undo_redo_state(self):
        """更新撤销/重做按钮状态"""
        can_undo = self.undo_manager.can_undo()
        can_redo = self.undo_manager.can_redo()

        self.undo_action.setEnabled(can_undo)
        self.redo_action.setEnabled(can_redo)
        self.undo_menu_action.setEnabled(can_undo)
        self.redo_menu_action.setEnabled(can_redo)

    # === 标注操作 ===

    def _delete_selected_annotation(self):
        """删除选中的标注"""
        if not self.image_canvas.selected_annotation:
            return

        self._on_annotation_deleted(self.image_canvas.selected_annotation)

    def _clear_current_annotations(self):
        """清空当前图片的所有标注"""
        if not self.dataset_manager or not self.current_image:
            return

        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if not img_ann or not img_ann.annotations:
            return

        reply = QMessageBox.question(
            self, "确认清空",
            "确定要清空当前图片的所有标注吗？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.undo_manager.save_state(img_ann.copy_annotations(), "清空标注")
            img_ann.clear_annotations()
            self.image_canvas.set_annotations([])
            self._update_undo_redo_state()
            self._update_image_status()

    # === 事件处理 ===

    def _on_image_selected(self, image_name: str):
        """图片选择事件"""
        if not self.dataset_manager:
            return

        self.current_image = image_name
        img_ann = self.dataset_manager.get_annotation(image_name)

        if img_ann:
            # 加载图片
            self.image_canvas.set_image(img_ann.image_path)

            # 设置标注
            self.image_canvas.set_annotations(img_ann.annotations)

            # 更新图片列表选中状态
            self.image_list_sidebar.set_current_image(image_name)

            # 更新状态栏
            self.image_info_label.setText(
                f"{image_name} | {img_ann.image_width}x{img_ann.image_height} | "
                f"标注: {len(img_ann.annotations)}"
            )

            # 更新图片状态
            self._update_image_status()

            # 重置撤销历史
            self.undo_manager.clear()
            self._update_undo_redo_state()

    def _on_class_selected(self, class_id: int, class_name: str):
        """类别选择事件"""
        self.current_class_id = class_id
        self.current_class_name = class_name
        self.image_canvas.set_current_class(class_id, class_name)

    def _on_class_added(self, class_name: str):
        """类别添加事件"""
        if self.dataset_manager:
            self.dataset_manager.add_class(class_name)

    def _on_annotation_created(self, annotation: Annotation):
        """标注创建事件"""
        if not self.dataset_manager or not self.current_image:
            return

        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if img_ann:
            # 保存撤销状态
            self.undo_manager.save_state(img_ann.copy_annotations(), "添加标注")

            # 使用当前选择的类别
            annotation.class_id = self.current_class_id
            annotation.class_name = self.current_class_name

            img_ann.add_annotation(annotation)
            self.image_canvas.set_annotations(img_ann.annotations)
            self._update_undo_redo_state()
            self._update_image_status()

    def _on_annotation_selected(self, annotation: Optional[Annotation]):
        """标注选择事件"""
        if annotation:
            self.status_label.setText(
                f"选中: {annotation.class_name} "
                f"[{annotation.bbox.x1}, {annotation.bbox.y1}, "
                f"{annotation.bbox.x2}, {annotation.bbox.y2}]"
            )

    def _on_annotation_modified(self, annotation: Annotation):
        """标注修改事件"""
        if self.dataset_manager and self.current_image:
            img_ann = self.dataset_manager.get_annotation(self.current_image)
            if img_ann:
                img_ann.is_saved = False
                self._update_image_status()

    def _on_annotation_deleted(self, annotation: Annotation):
        """标注删除事件"""
        if not self.dataset_manager or not self.current_image:
            return

        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if img_ann:
            self.undo_manager.save_state(img_ann.copy_annotations(), "删除标注")

            img_ann.remove_annotation(annotation)
            self.image_canvas.set_annotations(img_ann.annotations)
            self.image_canvas.selected_annotation = None
            self._update_undo_redo_state()
            self._update_image_status()

    def _select_class_by_index(self, index: int):
        """通过索引选择类别"""
        self.class_sidebar.set_current_class(index)
        class_id, class_name = self.class_sidebar.get_current_class()
        self.current_class_id = class_id
        self.current_class_name = class_name
        self.image_canvas.set_current_class(class_id, class_name)

    def _update_image_status(self):
        """更新图片状态显示"""
        if not self.dataset_manager or not self.current_image:
            return

        img_ann = self.dataset_manager.get_annotation(self.current_image)
        if img_ann:
            self.image_list_sidebar.update_image_status(
                self.current_image,
                len(img_ann.annotations) > 0,
                img_ann.is_saved
            )

    # === 帮助 ===

    def _show_shortcuts(self):
        """显示快捷键帮助"""
        shortcuts = """
快捷键列表:

文件操作:
  Ctrl+O    打开数据集文件夹
  Ctrl+S    保存当前标注
  Ctrl+Q    退出程序

导航:
  A         上一张图片
  D         下一张图片

标注操作:
  V         选择模式
  B         绘制模式
  E         编辑模式
  1-9       选择对应类别
  Delete    删除选中标注
  Ctrl+D    自动检测
  Ctrl+Z    撤销
  Ctrl+Y    重做

视图:
  Ctrl++    放大
  Ctrl+-    缩小
  Ctrl+0    适应窗口
  Ctrl+1    实际大小
  滚轮      缩放
  中键拖拽  平移
        """
        QMessageBox.information(self, "快捷键", shortcuts)

    def _show_about(self):
        """显示关于对话框"""
        about = """
YOLO数据集标注工具

版本: 1.0.0

功能:
- 支持YOLO/COCO/VOC格式
- 半自动标注
- 快捷键操作

依赖:
- PyQt5
- Ultralytics YOLOv8
- OpenCV
        """
        QMessageBox.about(self, "关于", about)

    def closeEvent(self, event):
        """关闭事件"""
        # 取消正在进行的加载
        if self._is_loading and self.dataset_manager:
            self.dataset_manager.cancel_loading()

        if self.dataset_manager and self.dataset_manager.has_unsaved_changes():
            reply = QMessageBox.question(
                self, "未保存的更改",
                "有未保存的标注更改，是否保存？",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )

            if reply == QMessageBox.Save:
                self._save_all_annotations()
            elif reply == QMessageBox.Cancel:
                event.ignore()
                return

        event.accept()

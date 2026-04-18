"""
撤销/重做系统
"""
from typing import List, Any, Optional
from dataclasses import dataclass
from copy import deepcopy
import logging

logger = logging.getLogger(__name__)


@dataclass
class HistoryState:
    """历史状态快照"""
    annotations: List[Any]  # Annotation列表的深拷贝
    action_description: str


class UndoRedoManager:
    """撤销/重做管理器"""

    MAX_HISTORY_SIZE = 50

    def __init__(self):
        self.undo_stack: List[HistoryState] = []
        self.redo_stack: List[HistoryState] = []

    def save_state(self, annotations: List[Any], action: str = "") -> None:
        """
        保存当前状态

        Args:
            annotations: 标注列表
            action: 操作描述
        """
        state = HistoryState(
            annotations=deepcopy(annotations),
            action_description=action
        )
        self.undo_stack.append(state)

        # 限制历史大小
        if len(self.undo_stack) > self.MAX_HISTORY_SIZE:
            self.undo_stack.pop(0)

        # 清空重做栈
        self.redo_stack.clear()

        logger.debug(f"保存状态: {action}, 撤销栈大小: {len(self.undo_stack)}")

    def undo(self) -> Optional[List[Any]]:
        """
        撤销操作

        Returns:
            撤销后的标注列表，如果无法撤销则返回None
        """
        if not self.undo_stack:
            return None

        # 弹出当前状态到重做栈
        current = self.undo_stack.pop()
        self.redo_stack.append(current)

        # 返回上一个状态
        if self.undo_stack:
            result = deepcopy(self.undo_stack[-1].annotations)
            logger.debug(f"撤销: {current.action_description}")
            return result
        else:
            logger.debug("撤销到初始状态")
            return []

    def redo(self) -> Optional[List[Any]]:
        """
        重做操作

        Returns:
            重做后的标注列表，如果无法重做则返回None
        """
        if not self.redo_stack:
            return None

        state = self.redo_stack.pop()
        self.undo_stack.append(state)

        logger.debug(f"重做: {state.action_description}")
        return deepcopy(state.annotations)

    def can_undo(self) -> bool:
        """是否可以撤销"""
        return len(self.undo_stack) > 0

    def can_redo(self) -> bool:
        """是否可以重做"""
        return len(self.redo_stack) > 0

    def clear(self) -> None:
        """清空历史记录"""
        self.undo_stack.clear()
        self.redo_stack.clear()
        logger.debug("清空历史记录")

    def get_undo_description(self) -> Optional[str]:
        """获取撤销操作的描述"""
        if self.undo_stack:
            return self.undo_stack[-1].action_description
        return None

    def get_redo_description(self) -> Optional[str]:
        """获取重做操作的描述"""
        if self.redo_stack:
            return self.redo_stack[-1].action_description
        return None

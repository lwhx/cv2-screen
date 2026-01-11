"""
cv2-screen - OpenCV 屏幕找图模块
=================================

基于 OpenCV 的屏幕找图模块，支持多尺度匹配和边缘检测兜底。

快速开始:
    >>> from cv2_screen import find_on_screen
    >>> result = find_on_screen("button.png")
    >>> if result.found:
    ...     print(f"找到！坐标: {result.center}")

使用 ScreenFinder 类:
    >>> from cv2_screen import ScreenFinder
    >>> with ScreenFinder(threshold=0.85) as finder:
    ...     result = finder.find("button.png", retry=3)
"""

from .screen_finder import (
    ScreenFinder,
    MatchResult,
    CachedTemplate,
    LRUCache,
    find_on_screen,
    find_all_on_screen,
    wait_until_appear,
    find_on_screen_region,
)

__all__ = [
    "ScreenFinder",
    "MatchResult",
    "CachedTemplate",
    "LRUCache",
    "find_on_screen",
    "find_all_on_screen",
    "wait_until_appear",
    "find_on_screen_region",
]

__version__ = "1.0.0"
__author__ = "Your Name"

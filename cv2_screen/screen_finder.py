"""
OpenCV 屏幕找图模块
==================
在当前屏幕截图中查找指定的小图（模板），支持多尺度匹配和边缘检测兜底。

功能特性:
- 只需提供小图路径，自动全屏截图
- 自动处理 PNG 透明通道、灰度/彩色、不同图片格式
- 多尺度模板匹配，适应 DPI / 缩放变化
- 边缘检测兜底，提升对亮度、主题变化的容错
- 支持重试机制，应对页面延迟加载
- 支持区域查找，提升性能
- LRU 模板缓存，避免重复读取且限制内存
- 工程级返回结构，便于后续逻辑判断
"""

import cv2
import numpy as np
import logging
import time
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Callable
from pathlib import Path
import mss

# 配置日志
logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """匹配结果数据类"""
    found: bool                                    # 是否找到
    center: Optional[Tuple[int, int]] = None       # 中心点坐标 (x, y)
    score: float = 0.0                             # 匹配相似度 (0.0 ~ 1.0)
    bbox: Optional[Tuple[int, int, int, int]] = None  # 边界框 (x, y, width, height)
    scale: float = 1.0                             # 匹配时的缩放比例
    method: str = ""                               # 匹配方法 ("template" 或 "edge")
    attempts: int = 1                              # 尝试次数
    elapsed_time: float = 0.0                      # 耗时（秒）

    def __repr__(self) -> str:
        if not self.found:
            return f"MatchResult(found=False, attempts={self.attempts}, elapsed={self.elapsed_time:.2f}s)"
        return (
            f"MatchResult(found=True, center={self.center}, "
            f"score={self.score:.4f}, bbox={self.bbox}, "
            f"scale={self.scale:.2f}, method='{self.method}', "
            f"attempts={self.attempts}, elapsed={self.elapsed_time:.2f}s)"
        )


@dataclass
class CachedTemplate:
    """缓存的模板数据"""
    image: np.ndarray
    alpha: Optional[np.ndarray]
    mtime: float  # 文件修改时间，用于判断是否需要重新加载


class LRUCache:
    """简单的 LRU 缓存实现"""

    def __init__(self, max_size: int = 20):
        self.max_size = max_size
        self._cache: OrderedDict[str, CachedTemplate] = OrderedDict()

    def get(self, key: str) -> Optional[CachedTemplate]:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def put(self, key: str, value: CachedTemplate) -> None:
        if key in self._cache:
            self._cache[key] = value
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self.max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                logger.debug(f"缓存已满，移除最旧模板: {oldest_key}")
            self._cache[key] = value

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)


class ScreenFinder:
    """
    屏幕找图类

    线程安全说明：
        此类不是线程安全的。如果需要在多线程环境中使用，
        请为每个线程创建独立的 ScreenFinder 实例，或使用外部锁机制。
    """

    # 高分阈值，超过此分数提前退出
    EARLY_EXIT_SCORE = 0.95

    # 默认缩放比例：从 1.0 开始向两边扩展
    DEFAULT_SCALES = [1.0, 1.1, 0.9, 1.25, 0.75, 1.5, 0.5, 2.0]

    def __init__(
        self,
        threshold: float = 0.8,
        scales: Optional[List[float]] = None,
        use_edge_fallback: bool = True,
        edge_threshold: float = 0.6,
        canny_threshold: Tuple[int, int] = (50, 150),
        monitor: int = 0,
        enable_cache: bool = True,
        cache_size: int = 20
    ):
        """
        初始化屏幕找图器

        Args:
            threshold: 模板匹配阈值 (0.0 ~ 1.0)，越高越严格
            scales: 多尺度匹配的缩放比例列表，默认从 1.0 开始向两边扩展
            use_edge_fallback: 是否启用边缘检测兜底
            edge_threshold: 边缘检测匹配阈值
            canny_threshold: Canny 边缘检测阈值 (low, high)
            monitor: 监视器索引，0 表示所有屏幕，1 表示第一个显示器，以此类推
            enable_cache: 是否启用模板缓存
            cache_size: 缓存最大数量（LRU 策略）
        """
        # 参数验证
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold 必须在 [0.0, 1.0] 范围内: {threshold}")
        if not 0.0 <= edge_threshold <= 1.0:
            raise ValueError(f"edge_threshold 必须在 [0.0, 1.0] 范围内: {edge_threshold}")
        if cache_size <= 0:
            raise ValueError(f"cache_size 必须大于 0: {cache_size}")
        if scales is not None:
            if not scales:
                raise ValueError("scales 不能为空列表")
            if any(s <= 0 for s in scales):
                raise ValueError("scales 中的所有值必须大于 0")

        self.threshold = threshold
        self.scales = scales or self.DEFAULT_SCALES.copy()
        self.use_edge_fallback = use_edge_fallback
        self.edge_threshold = edge_threshold
        self.canny_threshold = canny_threshold
        self.monitor = monitor
        self.enable_cache = enable_cache

        self._sct: Optional[mss.mss] = None
        self._template_cache = LRUCache(max_size=cache_size)

    def _get_sct(self) -> mss.mss:
        """延迟初始化 mss 实例"""
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def __enter__(self) -> "ScreenFinder":
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器出口"""
        self.close()

    def close(self) -> None:
        """释放资源"""
        if self._sct is not None:
            self._sct.close()
            self._sct = None
        self._template_cache.clear()
        logger.debug("ScreenFinder 资源已释放")

    def clear_cache(self) -> None:
        """清空模板缓存"""
        self._template_cache.clear()
        logger.debug("模板缓存已清空")

    def _validate_monitor(self) -> int:
        """验证并返回有效的监视器索引"""
        sct = self._get_sct()
        monitor_count = len(sct.monitors)

        if self.monitor < 0 or self.monitor >= monitor_count:
            available = list(range(monitor_count))
            raise ValueError(
                f"监视器索引 {self.monitor} 无效，可用索引: {available} "
                f"(0=全部屏幕, 1~{monitor_count-1}=各显示器)"
            )
        return self.monitor

    def capture_screen(
        self, region: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        截取屏幕图像

        Args:
            region: 可选的区域 (x, y, width, height)，不指定则截取整个屏幕

        Returns:
            屏幕截图的 numpy 数组 (BGR 格式)

        Raises:
            ValueError: 如果 region 宽高小于等于 0
        """
        sct = self._get_sct()
        monitor_idx = self._validate_monitor()

        if region is not None:
            x, y, w, h = region
            if x < 0 or y < 0:
                raise ValueError(f"region 坐标不能为负数: x={x}, y={y}")
            if w <= 0 or h <= 0:
                raise ValueError(f"region 宽高必须大于 0: width={w}, height={h}")
            # 强制转换为 Python int，避免 numpy 整数类型导致 mss JSON 序列化失败
            monitor = {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}
        else:
            monitor = sct.monitors[monitor_idx]

        screenshot = sct.grab(monitor)
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def load_template(
        self, template_path: str, use_cache: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        加载模板图片，自动处理各种格式

        Args:
            template_path: 模板图片路径
            use_cache: 是否使用缓存

        Returns:
            (BGR图像, Alpha通道或None) - 返回副本，修改不影响缓存
        """
        path = Path(template_path)
        if not path.exists():
            raise FileNotFoundError(f"模板图片不存在: {template_path}")

        path_str = str(path.resolve())
        mtime = path.stat().st_mtime

        # 检查缓存
        if self.enable_cache and use_cache:
            cached = self._template_cache.get(path_str)
            if cached is not None and cached.mtime == mtime:
                logger.debug(f"使用缓存模板: {template_path}")
                return (
                    cached.image.copy(),
                    cached.alpha.copy() if cached.alpha is not None else None
                )

        # 检查文件是否为空
        if path.stat().st_size == 0:
            raise ValueError(f"图片文件为空: {template_path}")

        # 读取图片（包含 Alpha 通道）
        # 使用 np.fromfile + cv2.imdecode 支持中文路径
        try:
            file_data = np.fromfile(path_str, dtype=np.uint8)
            if file_data.size == 0:
                raise ValueError(f"图片文件无数据: {template_path}")
            img = cv2.imdecode(file_data, cv2.IMREAD_UNCHANGED)
        except (OSError, ValueError) as e:
            raise ValueError(f"无法读取图片文件 {template_path}: {e}")
        except Exception:
            img = None

        if img is None:
            raise ValueError(f"图片格式损坏或无法解码: {template_path}")

        # 验证图片尺寸有效
        if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            raise ValueError(f"图片尺寸无效: {template_path}")

        alpha = None

        # 处理不同通道数
        if len(img.shape) == 2:
            # 灰度图，转换为 BGR，无 alpha 通道
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            alpha = None  # 显式声明无 alpha 通道
        elif img.shape[2] == 4:
            # BGRA 图，提取 alpha 通道，转换为 BGR
            alpha = img[:, :, 3]
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] != 3:
            raise ValueError(f"不支持的图像通道数: {img.shape[2]}")

        # 存入缓存
        if self.enable_cache:
            self._template_cache.put(
                path_str,
                CachedTemplate(
                    image=img.copy(),
                    alpha=alpha.copy() if alpha is not None else None,
                    mtime=mtime
                )
            )
            logger.debug(f"模板已缓存: {template_path} (缓存数量: {len(self._template_cache)})")

        return img, alpha

    def _resize_template(
        self, template: np.ndarray, scale: float, alpha: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """缩放模板图片，始终返回副本"""
        if math.isclose(scale, 1.0, rel_tol=1e-9, abs_tol=1e-12):
            # 返回副本，避免修改原数据
            return template.copy(), alpha.copy() if alpha is not None else None

        new_width = max(1, int(template.shape[1] * scale))
        new_height = max(1, int(template.shape[0] * scale))

        # 根据缩放方向选择合适的插值方法
        # INTER_AREA 适合缩小，INTER_LINEAR/CUBIC 适合放大
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

        resized_template = cv2.resize(
            template, (new_width, new_height), interpolation=interp
        )

        resized_alpha = None
        if alpha is not None:
            resized_alpha = cv2.resize(
                alpha, (new_width, new_height), interpolation=interp
            )

        return resized_template, resized_alpha

    def _template_match(
        self,
        screen: np.ndarray,
        template: np.ndarray,
        alpha: Optional[np.ndarray] = None
    ) -> Tuple[float, Tuple[int, int]]:
        """
        执行模板匹配

        Returns:
            (最大匹配分数, 最佳匹配位置左上角坐标)
        """
        if template.shape[0] > screen.shape[0] or template.shape[1] > screen.shape[1]:
            return 0.0, (0, 0)

        try:
            if alpha is not None:
                mask = alpha.astype(np.uint8)
                # 优先尝试 TM_CCOEFF_NORMED + Mask (OpenCV 4.5.0+ 支持)
                # CCOEFF 对亮度变化更鲁棒，效果优于 CCORR
                try:
                    result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED, mask=mask)
                except cv2.error:
                    # OpenCV 版本较低不支持 CCOEFF 的 mask，回退到 CCORR
                    result = cv2.matchTemplate(screen, template, cv2.TM_CCORR_NORMED, mask=mask)
            else:
                result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)

            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            return max_val, max_loc
        except cv2.error as e:
            logger.warning(f"模板匹配失败: {e}")
            return 0.0, (0, 0)

    def _edge_match(
        self, screen: np.ndarray, template: np.ndarray
    ) -> Tuple[float, Tuple[int, int]]:
        """
        边缘检测匹配（兜底方案）

        Returns:
            (最大匹配分数, 最佳匹配位置左上角坐标)
        """
        if template.shape[0] > screen.shape[0] or template.shape[1] > screen.shape[1]:
            return 0.0, (0, 0)

        try:
            screen_gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

            low, high = self.canny_threshold
            screen_edges = cv2.Canny(screen_gray, low, high)
            template_edges = cv2.Canny(template_gray, low, high)

            result = cv2.matchTemplate(screen_edges, template_edges, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            return max_val, max_loc
        except (cv2.error, ValueError) as e:
            logger.warning(f"边缘匹配失败: {e}")
            return 0.0, (0, 0)

    def _multi_scale_match(
        self,
        template: np.ndarray,
        alpha: Optional[np.ndarray],
        screen: np.ndarray,
        match_func: Callable[..., Tuple[float, Tuple[int, int]]],
        threshold: float,
        method_name: str,
        use_alpha: bool = True
    ) -> MatchResult:
        """
        多尺度匹配的通用逻辑

        Args:
            template: 模板图像
            alpha: Alpha 通道
            screen: 屏幕截图
            match_func: 匹配函数
            threshold: 匹配阈值
            method_name: 方法名称 ("template" 或 "edge")
            use_alpha: 是否使用 alpha 通道

        Returns:
            MatchResult 对象
        """
        best_result = MatchResult(found=False)
        best_score = 0.0

        for scale in self.scales:
            scaled_template, scaled_alpha = self._resize_template(template, scale, alpha)

            if use_alpha and scaled_alpha is not None:
                score, location = self._template_match(screen, scaled_template, scaled_alpha)
            else:
                score, location = match_func(screen, scaled_template)

            if score > best_score and score >= threshold:
                best_score = score
                h, w = scaled_template.shape[:2]
                center = (location[0] + w // 2, location[1] + h // 2)
                best_result = MatchResult(
                    found=True,
                    center=center,
                    score=score,
                    bbox=(location[0], location[1], w, h),
                    scale=scale,
                    method=method_name
                )

                if score >= self.EARLY_EXIT_SCORE:
                    logger.debug(f"{method_name} 高分匹配 ({score:.4f})，提前退出")
                    return best_result

        return best_result

    def _do_find(
        self,
        template: np.ndarray,
        alpha: Optional[np.ndarray],
        screen: np.ndarray
    ) -> MatchResult:
        """
        内部查找逻辑（单次尝试）

        Returns:
            MatchResult 对象
        """
        # 模板匹配
        result = self._multi_scale_match(
            template, alpha, screen,
            match_func=self._template_match,
            threshold=self.threshold,
            method_name="template",
            use_alpha=True
        )

        if result.found:
            return result

        # 边缘检测兜底
        if self.use_edge_fallback:
            result = self._multi_scale_match(
                template, alpha, screen,
                match_func=self._edge_match,
                threshold=self.edge_threshold,
                method_name="edge",
                use_alpha=False
            )

        return result

    def find(
        self,
        template_path: str,
        screen: Optional[np.ndarray] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
        retry: int = 0,
        retry_interval: float = 0.5
    ) -> MatchResult:
        """
        在屏幕中查找模板图片

        Args:
            template_path: 模板图片路径
            screen: 可选的屏幕截图，如果不提供则自动截取。
                     注意：如果同时提供 region，screen 参数将被忽略（自动截取区域）
            region: 可选的查找区域 (x, y, width, height)
            retry: 重试次数，0 表示不重试（只尝试 1 次）。
                   注意：如果同时提供 screen 和 retry > 0，
                         第一次使用提供的 screen，后续重试会自动截屏
            retry_interval: 重试间隔（秒）

        Returns:
            MatchResult 对象（坐标为全屏坐标）
        """
        # 参数验证
        if retry < 0:
            raise ValueError(f"retry 必须大于等于 0: {retry}")
        if retry_interval <= 0:
            raise ValueError(f"retry_interval 必须大于 0: {retry_interval}")

        start_time = time.time()
        template, alpha = self.load_template(template_path)

        # 警告：screen 参数与 retry > 0 的组合行为
        if screen is not None and retry > 0 and region is None:
            logger.warning(
                "提供了 screen 参数且 retry > 0：第一次使用提供的截图，"
                "后续重试将自动截取新的屏幕"
            )

        max_attempts = retry + 1
        # 如果同时指定了 region 和 screen，忽略 screen（因为需要区域截图）
        use_provided_screen = screen is not None and region is None

        for attempt in range(1, max_attempts + 1):
            # 截取屏幕（如果没有提供 screen 或指定了 region 或需要重试）
            if not use_provided_screen or attempt > 1:
                current_screen = self.capture_screen(region)
            else:
                current_screen = screen

            result = self._do_find(template, alpha, current_screen)
            result.attempts = attempt
            result.elapsed_time = time.time() - start_time

            if result.found:
                # 如果使用了区域查找，需要转换坐标到全屏坐标
                if region is not None and result.center and result.bbox:
                    ox, oy = region[0], region[1]
                    result.center = (result.center[0] + ox, result.center[1] + oy)
                    bx, by, bw, bh = result.bbox
                    result.bbox = (bx + ox, by + oy, bw, bh)

                logger.debug(f"找到目标，尝试 {attempt} 次，耗时 {result.elapsed_time:.2f}s")
                return result

            if attempt < max_attempts:
                logger.debug(f"第 {attempt} 次未找到，{retry_interval}s 后重试...")
                time.sleep(retry_interval)

        result.elapsed_time = time.time() - start_time
        logger.debug(f"未找到目标，共尝试 {max_attempts} 次，耗时 {result.elapsed_time:.2f}s")
        return result

    def find_in_region(
        self,
        template_path: str,
        region: Tuple[int, int, int, int],
        retry: int = 0,
        retry_interval: float = 0.5
    ) -> MatchResult:
        """
        在屏幕指定区域内查找模板图片

        Args:
            template_path: 模板图片路径
            region: 查找区域 (x, y, width, height)
            retry: 重试次数，0 表示不重试（只尝试 1 次）
            retry_interval: 重试间隔（秒），必须大于 0

        Returns:
            MatchResult 对象（坐标已转换为全屏坐标）

        Raises:
            ValueError: 如果 retry_interval 小于等于 0
        """
        return self.find(
            template_path,
            region=region,
            retry=retry,
            retry_interval=retry_interval
        )

    @staticmethod
    def _get_grid_key(x: int, y: int, grid_size: int) -> Tuple[int, int]:
        """计算网格坐标"""
        return (x // grid_size, y // grid_size)

    def _is_duplicate(
        self,
        center: Tuple[int, int],
        score: float,
        results_grid: Dict[Tuple[int, int], MatchResult],
        min_distance: int
    ) -> Tuple[bool, bool]:
        """
        检查是否重复，如果新分数更高则替换旧的

        Returns:
            (是否跳过, 是否移除了高分匹配)
        """
        gx, gy = self._get_grid_key(center[0], center[1], min_distance)
        min_distance_sq = min_distance * min_distance  # 使用平方比较，避免开方

        removed_high_score = False
        should_skip = False

        # 第一遍：删除所有分数更低的旧匹配
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                key = (gx + dx, gy + dy)
                if key in results_grid:
                    existing = results_grid[key]
                    if existing.center:
                        dist_sq = (
                            (center[0] - existing.center[0]) ** 2 +
                            (center[1] - existing.center[1]) ** 2
                        )
                        if dist_sq < min_distance_sq and score > existing.score:
                            # 新分数更高，删除旧的
                            if existing.score >= self.EARLY_EXIT_SCORE:
                                removed_high_score = True
                            del results_grid[key]

        # 第二遍：检查是否有分数更高或相等的旧匹配（需要跳过）
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                key = (gx + dx, gy + dy)
                if key in results_grid:
                    existing = results_grid[key]
                    if existing.center:
                        dist_sq = (
                            (center[0] - existing.center[0]) ** 2 +
                            (center[1] - existing.center[1]) ** 2
                        )
                        if dist_sq < min_distance_sq and score <= existing.score:
                            # 旧分数更高或相等，跳过新的
                            should_skip = True
                            break

        return should_skip, removed_high_score

    def find_all(
        self,
        template_path: str,
        screen: Optional[np.ndarray] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
        max_count: int = 10,
        min_distance: int = 10
    ) -> List[MatchResult]:
        """
        在屏幕中查找所有匹配的模板图片

        Args:
            template_path: 模板图片路径
            screen: 可选的屏幕截图，如果不提供则自动截取。
                     注意：如果同时提供 region，screen 参数将被忽略（自动截取区域）
            region: 可选的查找区域 (x, y, width, height)
            max_count: 最多返回的匹配数量
            min_distance: 匹配点之间的最小距离（去重用），必须大于 0

        Returns:
            MatchResult 对象列表（坐标为全屏坐标）

        Raises:
            ValueError: 如果 min_distance 小于等于 0
        """
        if min_distance <= 0:
            raise ValueError(f"min_distance 必须大于 0，当前值: {min_distance}")

        start_time = time.time()
        template, alpha = self.load_template(template_path)

        # 如果同时指定了 region 和 screen，忽略 screen（因为需要区域截图）
        use_provided_screen = screen is not None and region is None
        if use_provided_screen:
            current_screen = screen
            region_offset = None
        else:
            current_screen = self.capture_screen(region)
            region_offset = region if region is not None else None

        results_grid: Dict[Tuple[int, int], MatchResult] = {}
        high_score_count = 0  # 高分匹配计数

        for scale in self.scales:
            # 提前退出：仅当已找到足够多高分匹配时才提前退出
            # 普通匹配数量达标不应退出，因为其他尺度可能有更高分数的匹配
            if high_score_count >= max_count:
                logger.debug(f"已找到 {high_score_count} 个高分匹配，提前退出")
                break

            scaled_template, scaled_alpha = self._resize_template(template, scale, alpha)

            if scaled_template.shape[0] > current_screen.shape[0] or \
               scaled_template.shape[1] > current_screen.shape[1]:
                continue

            try:
                if scaled_alpha is not None:
                    mask = scaled_alpha.astype(np.uint8)
                    # 优先尝试 TM_CCOEFF_NORMED + Mask，对亮度变化更鲁棒
                    try:
                        result = cv2.matchTemplate(
                            current_screen, scaled_template, cv2.TM_CCOEFF_NORMED, mask=mask
                        )
                    except cv2.error:
                        # OpenCV 版本较低不支持 CCOEFF 的 mask，回退到 CCORR
                        result = cv2.matchTemplate(
                            current_screen, scaled_template, cv2.TM_CCORR_NORMED, mask=mask
                        )
                else:
                    result = cv2.matchTemplate(current_screen, scaled_template, cv2.TM_CCOEFF_NORMED)
            except cv2.error as e:
                logger.warning(f"find_all 模板匹配失败 (scale={scale}): {e}")
                continue

            locations = np.where(result >= self.threshold)
            h, w = scaled_template.shape[:2]

            # 按分数排序处理
            points = list(zip(*locations[::-1]))
            if not points:
                continue

            scores = [result[pt[1], pt[0]] for pt in points]
            sorted_indices = np.argsort(scores)[::-1]

            for idx in sorted_indices:
                if len(results_grid) >= max_count:
                    break

                pt = points[idx]
                score = scores[idx]
                center = (pt[0] + w // 2, pt[1] + h // 2)

                is_duplicate, removed_is_high_score = self._is_duplicate(
                    center, score, results_grid, min_distance
                )

                if not is_duplicate:
                    # 如果移除了旧的匹配且它是高分匹配，减少计数
                    if removed_is_high_score:
                        high_score_count -= 1

                    grid_key = self._get_grid_key(center[0], center[1], min_distance)
                    results_grid[grid_key] = MatchResult(
                        found=True,
                        center=center,
                        score=float(score),
                        bbox=(pt[0], pt[1], w, h),
                        scale=scale,
                        method="template"
                    )

                    if score >= self.EARLY_EXIT_SCORE:
                        high_score_count += 1

        # 边缘检测兜底：当模板匹配结果不足时尝试边缘匹配
        if self.use_edge_fallback and len(results_grid) < max_count:
            logger.debug("模板匹配结果不足，尝试边缘检测兜底")
            high_score_count = sum(1 for r in results_grid.values() if r.score >= self.EARLY_EXIT_SCORE)

            for scale in self.scales:
                # 提前退出：已找到足够多高分匹配
                if high_score_count >= max_count:
                    logger.debug(f"边缘检测：已找到 {high_score_count} 个高分匹配，提前退出")
                    break

                scaled_template, _ = self._resize_template(template, scale, None)

                if scaled_template.shape[0] > current_screen.shape[0] or \
                   scaled_template.shape[1] > current_screen.shape[1]:
                    continue

                try:
                    # 转换为灰度图并进行 Canny 边缘检测
                    screen_gray = cv2.cvtColor(current_screen, cv2.COLOR_BGR2GRAY)
                    template_gray = cv2.cvtColor(scaled_template, cv2.COLOR_BGR2GRAY)

                    low, high = self.canny_threshold
                    screen_edges = cv2.Canny(screen_gray, low, high)
                    template_edges = cv2.Canny(template_gray, low, high)

                    result = cv2.matchTemplate(screen_edges, template_edges, cv2.TM_CCOEFF_NORMED)
                except (cv2.error, ValueError) as e:
                    logger.warning(f"边缘检测失败 (scale={scale}): {e}")
                    continue

                # 使用较低的阈值获取候选点
                locations = np.where(result >= self.edge_threshold)
                h, w = scaled_template.shape[:2]

                points = list(zip(*locations[::-1]))
                if not points:
                    continue

                scores = [result[pt[1], pt[0]] for pt in points]
                sorted_indices = np.argsort(scores)[::-1]

                for idx in sorted_indices:
                    if len(results_grid) >= max_count:
                        break

                    pt = points[idx]
                    score = scores[idx]
                    center = (pt[0] + w // 2, pt[1] + h // 2)

                    is_duplicate, removed_is_high_score = self._is_duplicate(
                        center, score, results_grid, min_distance
                    )

                    if not is_duplicate:
                        if removed_is_high_score:
                            high_score_count -= 1

                        grid_key = self._get_grid_key(center[0], center[1], min_distance)
                        results_grid[grid_key] = MatchResult(
                            found=True,
                            center=center,
                            score=float(score),
                            bbox=(pt[0], pt[1], w, h),
                            scale=scale,
                            method="edge"
                        )

                        if score >= self.EARLY_EXIT_SCORE:
                            high_score_count += 1

        # 如果使用了区域查找，需要转换坐标到全屏坐标
        if region_offset is not None:
            ox, oy = region_offset[0], region_offset[1]
            for r in results_grid.values():
                if r.center:
                    r.center = (r.center[0] + ox, r.center[1] + oy)
                if r.bbox:
                    bx, by, bw, bh = r.bbox
                    r.bbox = (bx + ox, by + oy, bw, bh)

        results = list(results_grid.values())
        results.sort(key=lambda x: x.score, reverse=True)

        elapsed = time.time() - start_time
        for r in results:
            r.elapsed_time = elapsed

        return results[:max_count]

    def wait_for(
        self,
        template_path: str,
        timeout: float = 10.0,
        interval: float = 0.5
    ) -> MatchResult:
        """
        等待模板出现在屏幕上

        Args:
            template_path: 模板图片路径
            timeout: 超时时间（秒）
            interval: 检测间隔（秒）

        Returns:
            MatchResult 对象（包含尝试次数和耗时）
        """
        # 参数验证
        if timeout <= 0:
            raise ValueError(f"timeout 必须大于 0: {timeout}")
        if interval <= 0:
            raise ValueError(f"interval 必须大于 0: {interval}")

        start_time = time.time()
        attempts = 0

        # 预加载模板
        template, alpha = self.load_template(template_path)

        while True:
            attempts += 1
            screen = self.capture_screen()
            result = self._do_find(template, alpha, screen)

            elapsed = time.time() - start_time
            result.attempts = attempts
            result.elapsed_time = elapsed

            if result.found:
                logger.debug(f"等待成功，尝试 {attempts} 次，耗时 {elapsed:.2f}s")
                return result

            if elapsed >= timeout:
                logger.debug(f"等待超时，尝试 {attempts} 次，耗时 {elapsed:.2f}s")
                return result

            time.sleep(interval)

    def debug_save(
        self,
        template_path: str,
        output_path: str = "debug_match.png",
        screen: Optional[np.ndarray] = None
    ) -> MatchResult:
        """
        查找模板并保存调试图片

        Args:
            template_path: 模板图片路径
            output_path: 调试图片保存路径
            screen: 可选的屏幕截图

        Returns:
            MatchResult 对象
        """
        if screen is None:
            screen = self.capture_screen()

        # 直接加载模板并查找，避免重复调用 find
        start_time = time.time()
        template, alpha = self.load_template(template_path)
        result = self._do_find(template, alpha, screen)
        result.attempts = 1
        result.elapsed_time = time.time() - start_time

        debug_img = screen.copy()

        if result.found and result.bbox:
            x, y, w, h = result.bbox
            cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if result.center:
                cv2.circle(debug_img, result.center, 5, (0, 0, 255), -1)
            text = f"Score: {result.score:.4f} Scale: {result.scale:.2f}"
            cv2.putText(debug_img, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imwrite(output_path, debug_img)
        logger.info(f"调试图片已保存至: {output_path}")

        return result


# ==================== 便捷函数 ====================

def find_on_screen(
    template_path: str,
    threshold: float = 0.8,
    use_edge_fallback: bool = True,
    retry: int = 0,
    retry_interval: float = 0.5
) -> MatchResult:
    """
    便捷函数：在屏幕中查找模板

    Args:
        template_path: 模板图片路径
        threshold: 匹配阈值
        use_edge_fallback: 是否启用边缘检测兜底
        retry: 重试次数，0 表示不重试
        retry_interval: 重试间隔（秒）

    Returns:
        MatchResult 对象
    """
    with ScreenFinder(threshold=threshold, use_edge_fallback=use_edge_fallback) as finder:
        return finder.find(template_path, retry=retry, retry_interval=retry_interval)


def find_all_on_screen(
    template_path: str,
    threshold: float = 0.8,
    max_count: int = 10
) -> List[MatchResult]:
    """
    便捷函数：在屏幕中查找所有匹配的模板

    Args:
        template_path: 模板图片路径
        threshold: 匹配阈值
        max_count: 最多返回数量

    Returns:
        MatchResult 对象列表
    """
    with ScreenFinder(threshold=threshold) as finder:
        return finder.find_all(template_path, max_count=max_count)


def wait_until_appear(
    template_path: str,
    timeout: float = 10.0,
    threshold: float = 0.8,
    interval: float = 0.5
) -> MatchResult:
    """
    便捷函数：等待模板出现

    Args:
        template_path: 模板图片路径
        timeout: 超时时间（秒）
        threshold: 匹配阈值
        interval: 检测间隔（秒）

    Returns:
        MatchResult 对象
    """
    with ScreenFinder(threshold=threshold) as finder:
        return finder.wait_for(template_path, timeout=timeout, interval=interval)


def find_on_screen_region(
    template_path: str,
    region: Tuple[int, int, int, int],
    threshold: float = 0.8,
    retry: int = 0,
    retry_interval: float = 0.5
) -> MatchResult:
    """
    便捷函数：在屏幕指定区域内查找模板

    Args:
        template_path: 模板图片路径
        region: 查找区域 (x, y, width, height)
        threshold: 匹配阈值
        retry: 重试次数
        retry_interval: 重试间隔（秒）

    Returns:
        MatchResult 对象
    """
    with ScreenFinder(threshold=threshold) as finder:
        return finder.find_in_region(
            template_path, region, retry=retry, retry_interval=retry_interval
        )


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 配置日志输出
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    print("=" * 60)
    print("OpenCV 屏幕找图模块 - 使用示例")
    print("=" * 60)

    print("""
使用方法一：便捷函数

    from screen_finder import (
        find_on_screen,
        find_all_on_screen,
        wait_until_appear,
        find_on_screen_region  # 注意：模块级函数名与类方法不同
    )

    # 查找单个目标（页面可能还没出现时，加 retry）
    result = find_on_screen("button.png", retry=5, retry_interval=0.3)
    if result.found:
        print(f"找到了！中心坐标: {result.center}")
        print(f"尝试次数: {result.attempts}, 耗时: {result.elapsed_time:.2f}s")

    # 在指定区域内查找（提升性能）
    result = find_on_screen_region("icon.png", region=(100, 100, 500, 400))

    # 查找所有目标
    results = find_all_on_screen("icon.png", max_count=5)
    for i, r in enumerate(results):
        print(f"目标 {i+1}: {r.center}, 分数: {r.score:.4f}")

    # 等待目标出现
    result = wait_until_appear("loading.png", timeout=30)
    if result.found:
        print(f"加载完成！等待了 {result.elapsed_time:.2f}s")

使用方法二：ScreenFinder 类（推荐长期使用）

    from screen_finder import ScreenFinder

    # 使用上下文管理器（自动释放资源）
    with ScreenFinder(
        threshold=0.85,
        scales=[1.0, 1.1, 0.9, 1.25, 0.75],  # 从 1.0 开始向两边扩展
        use_edge_fallback=True,
        edge_threshold=0.6,
        canny_threshold=(30, 100),  # 可自定义 Canny 阈值
        monitor=1,
        enable_cache=True,
        cache_size=30               # LRU 缓存最大数量
    ) as finder:

        # 带重试的查找
        result = finder.find("target.png", retry=3, retry_interval=0.5)

        # 区域查找（类方法名为 find_in_region）
        result = finder.find_in_region("button.png", region=(0, 0, 800, 600))

        # 复用屏幕截图
        screen = finder.capture_screen()
        result1 = finder.find("button1.png", screen=screen)
        result2 = finder.find("button2.png", screen=screen)

        # 保存调试图片
        result = finder.debug_save("target.png", "debug_output.png")

        # 手动清空缓存
        finder.clear_cache()

MatchResult 结构:

    @dataclass
    class MatchResult:
        found: bool                    # 是否找到
        center: Tuple[int, int]        # 中心点坐标 (x, y)
        score: float                   # 匹配相似度 (0.0 ~ 1.0)
        bbox: Tuple[int, int, int, int]  # 边界框 (x, y, width, height)
        scale: float                   # 匹配时的缩放比例
        method: str                    # 匹配方法 ("template" 或 "edge")
        attempts: int                  # 尝试次数
        elapsed_time: float            # 耗时（秒）

配置日志:

    import logging
    logging.basicConfig(level=logging.DEBUG)  # 查看详细日志
    logging.basicConfig(level=logging.WARNING)  # 只看警告和错误
""")
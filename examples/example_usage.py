"""
screen_finder 模块使用示例
演示各种查找功能的使用方法
"""

import logging
import time
from screen_finder import (
    ScreenFinder,
    find_on_screen,
    find_all_on_screen,
    wait_until_appear,
    find_on_screen_region,
    MatchResult
)

# 配置日志：查看调试信息
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def print_result(result: MatchResult, prefix: str = "") -> None:
    """打印匹配结果"""
    status = "✓ 找到" if result.found else "✗ 未找到"
    print(f"{prefix}{status}")
    if result.found:
        print(f"  中心坐标: {result.center}")
        print(f"  匹配分数: {result.score:.4f}")
        print(f"  边界框: {result.bbox}")
        print(f"  缩放比例: {result.scale:.2f}")
        print(f"  匹配方法: {result.method}")
    print(f"  尝试次数: {result.attempts}, 耗时: {result.elapsed_time:.2f}s")
    print()


# ==================== 示例 1: 便捷函数 ====================
def example_1_simple_find():
    """示例 1: 使用便捷函数进行简单查找"""
    print("=" * 50)
    print("示例 1: 便捷函数 - 简单查找")
    print("=" * 50)

    # 假设有一个模板图片 "button.png"
    # 实际使用时请替换为你自己的图片路径

    # 1.1 基本查找
    result = find_on_screen("button.png")
    print_result(result, "1.1 基本查找: ")

    # 1.2 带重试的查找（适用于页面延迟加载）
    result = find_on_screen("button.png", retry=5, retry_interval=0.3)
    print_result(result, "1.2 带重试查找: ")

    # 1.3 自定义阈值
    result = find_on_screen("button.png", threshold=0.9)
    print_result(result, "1.3 高阈值查找: ")


# ==================== 示例 2: 区域查找 ====================
def example_2_region_find():
    """示例 2: 在指定区域内查找"""
    print("=" * 50)
    print("示例 2: 区域查找")
    print("=" * 50)

    # 在屏幕的某个区域内查找，提升性能
    # region = (x, y, width, height)
    result = find_on_screen_region(
        "icon.png",
        region=(100, 100, 500, 400),
        retry=2
    )
    print_result(result, "区域查找: ")


# ==================== 示例 3: 查找所有目标 ====================
def example_3_find_all():
    """示例 3: 查找所有匹配的目标"""
    print("=" * 50)
    print("示例 3: 查找所有目标")
    print("=" * 50)

    results = find_all_on_screen("icon.png", max_count=10, threshold=0.8)

    print(f"找到 {len(results)} 个匹配:")
    for i, r in enumerate(results, 1):
        print(f"  {i}. 位置: {r.center}, 分数: {r.score:.4f}")
    print()


# ==================== 示例 4: 等待出现 ====================
def example_4_wait_for():
    """示例 4: 等待目标出现"""
    print("=" * 50)
    print("示例 4: 等待目标出现")
    print("=" * 50)

    print("等待 loading.png 消失（或目标按钮出现）...")
    result = wait_until_appear(
        "confirm_button.png",
        timeout=30,      # 最多等待 30 秒
        interval=0.5,    # 每 0.5 秒检查一次
        threshold=0.85
    )
    print_result(result, "等待结果: ")


# ==================== 示例 5: ScreenFinder 类 ====================
def example_5_finder_class():
    """示例 5: 使用 ScreenFinder 类（推荐用于长期使用）"""
    print("=" * 50)
    print("示例 5: ScreenFinder 类")
    print("=" * 50)

    # 使用上下文管理器，自动释放资源
    with ScreenFinder(
        threshold=0.85,
        scales=[1.0, 1.1, 0.9, 1.25, 0.75],  # 从 1.0 开始向两边扩展
        use_edge_fallback=True,
        edge_threshold=0.6,
        canny_threshold=(30, 100),
        enable_cache=True,
        cache_size=30
    ) as finder:

        # 5.1 多次查找，复用缓存
        print("5.1 多次查找:")
        for target in ["button1.png", "button2.png", "button3.png"]:
            result = finder.find(target, retry=1)
            print(f"  {target}: {'找到' if result.found else '未找到'}")
        print()

        # 5.2 复用屏幕截图（提升性能）
        print("5.2 复用屏幕截图:")
        screen = finder.capture_screen()
        result1 = finder.find("target1.png", screen=screen)
        result2 = finder.find("target2.png", screen=screen)
        print(f"  target1.png: {'找到' if result1.found else '未找到'}")
        print(f"  target2.png: {'找到' if result2.found else '未找到'}")
        print()

        # 5.3 区域查找
        print("5.3 区域查找:")
        result = finder.find_in_region("close_button.png", region=(0, 0, 200, 200))
        print_result(result, "  ")

        # 5.4 保存调试图片
        print("5.4 保存调试图片:")
        result = finder.debug_save("target.png", "debug_output.png")
        print(f"  调试图片已保存: debug_output.png")
        print(f"  匹配结果: {'找到' if result.found else '未找到'}")
        print()

        # 5.5 查看缓存状态
        print(f"5.5 当前缓存数量: {len(finder._template_cache)}")

        # 5.6 手动清空缓存
        finder.clear_cache()
        print(f"  清空后缓存数量: {len(finder._template_cache)}")
        print()


# ==================== 示例 6: 实际应用场景 ====================
def example_6_real_world():
    """示例 6: 实际应用 - 自动化点击流程"""
    print("=" * 50)
    print("示例 6: 实际应用 - 自动化点击流程")
    print("=" * 50)

    def simulate_click(x: int, y: int):
        """模拟点击（示例）"""
        print(f"  [模拟点击] 坐标: ({x}, {y})")
        # 实际使用时可以配合 pyautogui:
        # import pyautogui
        # pyautogui.click(x, y)

    with ScreenFinder(threshold=0.85) as finder:
        # 场景: 等待加载完成 -> 点击按钮 -> 等待确认 -> 点击确认

        # 6.1 等待加载完成
        print("6.1 等待页面加载...")
        result = finder.wait_for("loading_done.png", timeout=10)
        if not result.found:
            print("  页面加载超时！")
            return

        # 6.2 查找并点击主按钮
        print("6.2 查找主按钮...")
        result = finder.find("main_button.png", retry=3)
        if result.found and result.center:
            simulate_click(*result.center)

        # 6.3 等待弹窗出现
        print("6.3 等待弹窗...")
        time.sleep(0.5)  # 等待动画
        result = finder.find("popup.png")
        if not result.found:
            print("  弹窗未出现")
            return

        # 6.4 在弹窗区域内查找确认按钮
        print("6.4 在弹窗区域查找确认按钮...")
        # 假设弹窗在屏幕中央区域
        popup_region = (400, 300, 400, 300)  # 根据实际情况调整
        result = finder.find_in_region("confirm_button.png", region=popup_region)
        if result.found and result.center:
            simulate_click(*result.center)
            print("  流程完成！")
        else:
            print("  未找到确认按钮")

    print()


# ==================== 示例 7: 批量处理 ====================
def example_7_batch_process():
    """示例 7: 批量查找多个目标"""
    print("=" * 50)
    print("示例 7: 批量处理")
    print("=" * 50)

    targets = [
        ("icon1.png", 0.9),
        ("icon2.png", 0.85),
        ("icon3.png", 0.8),
    ]

    with ScreenFinder() as finder:
        screen = finder.capture_screen()  # 只截屏一次

        results = []
        for target_path, threshold in targets:
            result = finder.find(target_path, screen=screen, retry=0)
            results.append((target_path, result))

        print("批量查找结果:")
        for path, result in results:
            status = "✓" if result.found else "✗"
            print(f"  {status} {path}: 分数={result.score:.4f}")

    print()


# ==================== 示例 8: 新增功能演示 ====================
def example_8_new_features():
    """示例 8: 新增功能演示（monitor、cache_size、min_distance）"""
    print("=" * 50)
    print("示例 8: 新增功能演示")
    print("=" * 50)

    # 8.1 多显示器支持
    print("8.1 多显示器支持:")
    print("  monitor=0  -> 所有屏幕（拼接）")
    print("  monitor=1  -> 第一个显示器")
    print("  monitor=2  -> 第二个显示器")
    print()

    # 8.2 自定义缓存大小
    print("8.2 自定义缓存大小:")
    with ScreenFinder(
        threshold=0.85,
        cache_size=50  # 增大缓存，适合大量模板场景
    ) as finder:
        print(f"  缓存容量: 50 个模板")
        print(f"  当前缓存: {len(finder._template_cache)} 个")
    print()

    # 8.3 find_all 使用 min_distance 参数控制去重距离
    print("8.3 find_all 去重距离控制:")
    with ScreenFinder() as finder:
        # min_distance=10: 匹配点间距至少 10 像素（默认值）
        results_close = finder.find_all("icon.png", max_count=10, min_distance=10)
        print(f"  min_distance=10:  找到 {len(results_close)} 个")

        # min_distance=50: 匹配点间距至少 50 像素（去重更严格）
        results_far = finder.find_all("icon.png", max_count=10, min_distance=50)
        print(f"  min_distance=50:  找到 {len(results_far)} 个")
    print()

    # 8.4 canny_threshold 自定义边缘检测阈值
    print("8.4 自定义 Canny 边缘检测阈值:")
    with ScreenFinder(
        canny_threshold=(30, 100),  # (低阈值, 高阈值)
        use_edge_fallback=True
    ) as finder:
        print("  canny_threshold=(30, 100): 对弱边缘更敏感")
        print("  canny_threshold=(50, 150): 默认值，平衡灵敏度")
        print("  canny_threshold=(80, 200): 只检测强边缘")
    print()

    # 8.5 组合使用多个新参数
    print("8.5 组合使用多个新参数:")
    with ScreenFinder(
        threshold=0.85,
        scales=[1.0, 1.1, 0.9, 1.25],  # 自定义缩放比例
        use_edge_fallback=True,
        edge_threshold=0.7,          # 边缘检测阈值
        canny_threshold=(30, 100),   # Canny 阈值
        monitor=1,                   # 使用第一个显示器
        enable_cache=True,
        cache_size=30                # 缓存大小
    ) as finder:
        print("  已创建高性能配置的 ScreenFinder 实例")
        print(f"  配置: threshold=0.85, 4种缩放比例, monitor=1, cache=30")
    print()


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("screen_finder 使用示例集合")
    print("=" * 50 + "\n")

    # 取消注释想要运行的示例:

    # example_1_simple_find()
    # example_2_region_find()
    # example_3_find_all()
    # example_4_wait_for()
    # example_5_finder_class()
    # example_6_real_world()
    # example_7_batch_process()
    # example_8_new_features()  # 新增功能演示

    print("\n提示: 取消注释上面的 example_*() 函数调用来运行对应示例")
    print("注意: 请将图片路径替换为你实际的模板图片路径\n")

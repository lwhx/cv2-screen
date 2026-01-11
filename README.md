# cv2-screen

> 基于 OpenCV 的屏幕找图模块，支持多尺度匹配和边缘检测兜底

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 特性

- 🎯 **高精度匹配** - 基于 OpenCV 模板匹配，支持多尺度缩放
- 🔍 **边缘检测兜底** - Canny 边缘检测应对亮度/主题变化
- 💾 **LRU 缓存** - 自动缓存模板，避免重复读取
- 🖥️ **多显示器支持** - 支持指定显示器或全屏拼接
- 🔄 **重试机制** - 应对页面延迟加载
- 📦 **开箱即用** - 简洁的 API，便捷函数

## 安装

```bash
# 从 GitHub 安装
pip install git+https://github.com/yourusername/cv2-screen.git

# 或者克隆后使用
git clone https://github.com/yourusername/cv2-screen.git
cd cv2-screen
pip install -e .
```

### 依赖

- Python 3.8+
- opencv-python >= 4.5.0
- numpy >= 1.19.0
- mss >= 9.0.0

## 快速开始

### 便捷函数

```python
from cv2_screen import find_on_screen

# 查找单个目标
result = find_on_screen("button.png", retry=3)
if result.found:
    print(f"找到！坐标: {result.center}, 分数: {result.score}")

# 等待目标出现
from cv2_screen import wait_until_appear
result = wait_until_appear("loading_done.png", timeout=30)
```

### ScreenFinder 类

```python
from cv2_screen import ScreenFinder

with ScreenFinder(threshold=0.85) as finder:
    # 查找单个目标
    result = finder.find("button.png", retry=3)

    # 在区域内查找
    result = finder.find_in_region("icon.png", region=(0, 0, 800, 600))

    # 查找所有匹配
    results = finder.find_all("icon.png", max_count=10, min_distance=50)

    # 等待出现
    result = finder.wait_for("confirm.png", timeout=10)

    # 保存调试图片
    result = finder.debug_save("target.png", "debug.png")
```

### 高级配置

```python
with ScreenFinder(
    threshold=0.85,              # 匹配阈值
    scales=[1.0, 1.1, 0.9],      # 缩放比例
    use_edge_fallback=True,      # 启用边缘检测兜底
    edge_threshold=0.6,          # 边缘检测阈值
    canny_threshold=(30, 100),   # Canny 阈值
    monitor=1,                   # 使用第一个显示器
    cache_size=50                # 缓存大小
) as finder:
    result = finder.find("target.png")
```

## API 文档

### MatchResult

匹配结果数据类：

| 字段 | 类型 | 说明 |
|------|------|------|
| `found` | bool | 是否找到 |
| `center` | Tuple[int, int] | 中心点坐标 |
| `score` | float | 匹配分数 (0.0 ~ 1.0) |
| `bbox` | Tuple[int, int, int, int] | 边界框 (x, y, w, h) |
| `scale` | float | 匹配时的缩放比例 |
| `method` | str | 匹配方法 ("template" 或 "edge") |
| `attempts` | int | 尝试次数 |
| `elapsed_time` | float | 耗时（秒） |

### 便捷函数

| 函数 | 说明 |
|------|------|
| `find_on_screen(path, ...)` | 在屏幕中查找单个目标 |
| `find_all_on_screen(path, ...)` | 查找所有匹配目标 |
| `wait_until_appear(path, ...)` | 等待目标出现 |
| `find_on_screen_region(path, region, ...)` | 在指定区域内查找 |

更多示例请查看 [examples/](examples/) 目录。

## 开发

```bash
# 克隆仓库
git clone https://github.com/yourusername/cv2-screen.git
cd cv2-screen

# 安装开发依赖
pip install -e .

# 运行示例
python examples/example_usage.py
```

## License

[MIT](LICENSE)

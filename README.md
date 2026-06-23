# MV-CA050 相机 YOLO11 实时检测项目

## 项目概况

基于 Hikvision MVS SDK 的工业相机实时拉流程序，集成 Ultralytics YOLO11 做目标检测，实时显示检测框与坐标。

---

## 硬件信息

| 项目 | 内容 |
|------|------|
| 相机型号 | MV-CA050-10GC（GigE 彩色相机） |
| 接口 | GigE Vision |
| IP 地址 | 192.168.1.253 |
| 序列号 | 00C79647866 |
| SDK 版本 | MVS V4.8.0（Windows） |
| SDK 路径 | C:\Program Files (x86)\MVS\ |
| 环境变量 | MVCAM_COMMON_RUNENV |

## 软件环境

| 项目 | 内容 |
|------|------|
| Python | 3.10 |
| 虚拟环境 | venv\ |
| IDE | PyCharm |
| 操作系统 | Windows |

### 依赖包

- opencv-python：图像显示、绘制检测框
- numpy：图像数组操作
- ultralytics：YOLO11 模型推理

## 项目结构

```
E:\py\camera_yolo_detection\
  main.py             主程序
  requirements.txt    依赖列表
  README.md           项目文档
  venv\               虚拟环境
  MvImport\           SDK Python 接口（备份）
```

## 程序流程

1. 初始化SDK -> 枚举设备 -> 用户选择 -> 创建句柄 -> 打开设备
2. 优化网络包大小（GigE）-> 连续触发模式 -> 加载YOLO -> 开始取流
3. 主循环：取帧 -> 转numpy -> YOLO推理 -> 画框+坐标 -> 显示 -> 按键
4. 按q退出 -> 停止取流 -> 关闭设备 -> 销毁句柄 -> 反初始化SDK

### 函数说明

- IsMonoPixelFormat() / IsHBPixelFormat()：判断像素格式类型
- frame_to_numpy_bgr()：SDK帧数据转BGR numpy数组
- draw_predictions()：绘制检测框、标签、坐标

### 按键

| 按键 | 功能 |
|------|------|
| q | 退出 |
| s | 保存当前帧 |

## 运行

终端：
  python main.py（在 venv 环境下）

PyCharm：打开项目目录 -> 解释器选 venv\Scripts\python.exe -> 运行

## 注意事项

- 相机通过网线连接，IP 同网段（默认 192.168.1.253）
- 首次运行 YOLO 自动下载 yolo11n.pt（~5MB）到 %%APPDATA%%\Ultralytics\
- 更换模型修改 main.py 中的 YOLO("...") 路径
- PyCharm 调试模式推理慢，建议 Run 模式

## 模型

当前使用 yolo11n.pt（YOLO11 nano），首次运行自动下载。

## 创建时间

2026-06-23

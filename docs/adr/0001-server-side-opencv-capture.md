# 服务端 OpenCV 直采 + 网页纯展示 GUI，替代浏览器抓帧重编码

- **Status**: Accepted
- **Accepted on**: 2026-12-27
- **Date**: 2026-12-27
- **Owner**: 闫正

## Context

本项目最初实时网页版采用浏览器 `getUserMedia` 打开摄像头，在 `<canvas>` 上截图编码成 JPEG/PNG 后逐帧 HTTP POST 给 Python 后端。长会话调试中发现：同一受试者、同一台灯照明条件下，浏览器链路送入后端的信号频繁锁到 55–62 bpm 假峰（同期 BLE 心率带为 70–90 bpm，甚至一度到 72–76 稳定时网页锁在 55–60），而 Python OpenCV DirectShow 直连摄像头得到的未二次压缩帧在同一位置能稳定给出 78–80 bpm（与心率带一致）。

具体污染源包括：浏览器 `<video>` 解码/重采样与摄像头硬件帧率不同步、非均匀送帧间隔（部分间隔 120–139 ms）、`canvas.toDataURL` 二次有损压缩与色彩空间往返，以及隐藏/遮挡标签页对前端定时器的节流（远端桌面场景页面 `visibilityState` 常为 `hidden`）。同时排查中还遇到浏览器 `applyConstraints` 手动曝光参数卡死驱动或返回 `setPhotoOptions failed` 的问题。

## Decision

实时网页监测默认采用**服务端直采（Server Camera Capture）**：后端 `AppState` 启动独立的 OpenCV `VideoCapture` 采集线程，直接拿未二次压缩的 BGR 帧喂给 `FaceSkinTracker` 和 `RealTimePOSEstimator`，以单调时钟 `time.perf_counter()` 计时；浏览器通过 `/stream.mjpg` 接收预览视频、通过 `/api/state` 轮询心率与频谱结果。网页不再需要 `getUserMedia` 摄像头权限，只保留浏览器端 Web Bluetooth 连接**参考心率**胸带的职责。保留 `--no-camera` 与 `POST /api/frame` 作为兼容与测试入口。

## Considered Options

- **继续使用浏览器 `getUserMedia` + 无损 PNG 逐帧 POST**：消除了二次 JPEG 有损量化，但实测仍锁到 55–60 bpm 错误峰（覆盖率 67%、MAE 16.62 bpm），且受标签页可见性/节流与浏览器约束接口缺陷影响，未能根治。
- **让服务端通过 MJPEG 把摄像头再推给浏览器 `<video>`、浏览器再回传 ROI 给后端**：多绕一圈编解码和回传，复杂且重新引入延迟，不采用。
- **纯本地桌面 GUI（如 OpenCV 窗口）**：偏离本项目“HTML 网页 GUI demo + 开源仓库演示”的目标，不采用。

## Consequences

- **正面**：信号来源干净且与离线帧处理方式一致；后端线程不受浏览器后台节流影响；网页刷新或关闭预览不影响后端连续估计；心率带 BLE 在旧页面保持连接也不会与新页面冲突。
- **负面与边界**：摄像头物理上属于**运行服务端的那台电脑**——若用户在别的机器上用浏览器远程访问网页，看到的是服务端所在机器的摄像头，而不是浏览者面前的摄像头；服务端与其他占用摄像头的程序（Zoom 等）互斥；服务端需处理 MJPEG 客户端断开异常并关闭连接释放资源。
- `app/server.py --self-test` 必须保持不打开物理摄像头（`AppState()` 默认 `enable_camera=False`）。

## Compliance

- 默认启动 `python app/server.py` 时服务端自行打开摄像头，前端 `<img id="video">` 加载 `/stream.mjpg` 并通过 `/api/state` 更新读数。
- `/stream.mjpg` 写出数据必须在 `state.lock` 之外进行，避免慢客户端阻塞采集线程。
- 提交前通过：`python -m unittest discover -s tests -v`（8/8）与 `python app/server.py --self-test`。

## Notes

- 2026-12-27 服务端直采正式版活体浏览器实测（60 s、30 次两秒快照）：26/30 次有读数（覆盖率 87%），对同期心率带 MAE 6.42 bpm，22/26（85%）在 ±10 bpm 内；首段静息 75–81 bpm 对心率带 77–79 bpm。详见根目录 `README.md` 第 4 节。

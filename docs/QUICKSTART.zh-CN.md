# 实时摄像头心率监测：从零配置与运行手册（中文）

本文档专门讲 **浏览器网页实时监测（`app/`）** 怎么从零搭环境、怎么启动、每个指标是什么意思、出问题怎么排查。离线数据集基准的复现命令见根目录 `README.md` 第 2 节。

---

## 1. 从零配置 Python 环境（只需要做一次）

需要：**Anaconda / Miniconda**（默认装在用户目录 `%USERPROFILE%\anaconda3`）和 Python 3.10+。网页后端只用标准库 `http.server`，**不需要装 Flask、不需要装 PyTorch**。

### 方案 A：直接用你现有的 `rppg-toolbox` 环境（已建好的机器最快）

打开 **Anaconda Prompt**（或在普通 CMD 里先执行 `call %USERPROFILE%\anaconda3\condabin\conda.bat activate rppg-toolbox`），确认里面有 `numpy / scipy / opencv-python`（本项目开发机已有 `rppg-toolbox` 环境，无需重装）。

### 方案 B：全新建一个干净环境（换电脑或重装时）

在 **Anaconda Prompt** 里依次执行：

```bat
conda create -n rppg-monitor python=3.10 -y
conda activate rppg-monitor
cd /d <你的仓库目录>   REM 例如 C:\max4877654\ERG4901-rPPG
python -m pip install -r requirements.txt
```

参数解释：
- `conda create -n rppg-monitor python=3.10 -y`：新建名为 `rppg-monitor` 的隔离环境，指定 Python 3.10，`-y` 表示自动确认不逐个问 yes/no。
- `cd /d ...`：`/d` 允许跨盘符切换目录。
- `python -m pip install -r requirements.txt`：用**当前这个环境**的 pip 安装 `requirements.txt` 里列出的三个包（`numpy>=1.24,<2.0`、`scipy>=1.10,<1.12`、`opencv-python>=4.8,<5.0`），避免 pip 装错到别的 Python。

如果网络下不动 pip 包（开了代理但终端没走代理时），可任选其一：
- 临时指定本机代理（前提是你的代理软件在跑）：`python -m pip install -r requirements.txt --proxy http://127.0.0.1:7897`
- 或用清华镜像源：`python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

---

## 2. 启动网页（三种方式任选）

### 方式 1：双击 `run_webcam_app.bat`（最省事）

直接双击项目根目录的 `run_webcam_app.bat`。它会按顺序自动寻找：
1. 环境变量 `RPPG_PYTHON` 指定的 Python（高级可选）；
2. 当前已激活 Conda 环境的 Python；
3. 你电脑标准 Conda 目录下的 `rppg-toolbox` 或 `rppg-monitor` 环境的 `python.exe`（**会自动绕过 PATH 里没有装 cv2 的系统/Kimi Python**）；
4. 最后才试 PATH 里的 `python`，且先试导入 `numpy/scipy/cv2`，导入失败绝不硬跑。

找到后自动启动服务并打开浏览器 `http://127.0.0.1:8765/`。若失败，黑窗口会**停在报错页面等你按键**，不会一闪而过。

### 方式 2：CMD / Anaconda Prompt 手动三行（你上次用成功的方式）

在普通 CMD 中：
```bat
call %USERPROFILE%\anaconda3\condabin\conda.bat activate rppg-toolbox
cd /d C:\max4877654\ERG4901-rPPG
python app\server.py
```
（如果你开的就是 Anaconda Prompt，第一行换成 `conda activate rppg-toolbox` 即可。）

### 方式 3：常用可选参数

- 默认浏览器没自动弹出：手动在浏览器输入 `http://127.0.0.1:8765/`。
- 提示端口 8765 被占用（通常是上一个黑窗口还在跑）：**关掉旧黑窗口**（或在旧窗口按 `Ctrl+C`），或者换一个端口：
  `python app\server.py --port 8766`（然后浏览器访问 `http://127.0.0.1:8766/`）。

---

## 3. 第一次实测怎么做最准

1. **光线比像素重要**：让光源（台灯/窗光）在你**正前方或斜前方 45°** 照到脸，避免人背靠亮窗/亮白墙（背光会让摄像头按背景曝光、把脸压暗，脉搏信号直接掉到噪声水平）。
2. **离摄像头约 50–70 cm**，保持脸部正对屏幕，不要频繁说话、点头或转头。戴眼镜不影响脸颊 ROI（ROI 设计在镜片下沿之外），尽量避免镜片反强光正对着镜头。
3. 点页面左侧 **Start Camera**，浏览器弹权限时点“允许”。如果 Windows 或浏览器拒绝了摄像头，去 Windows **设置 → 隐私和安全性 → 相机 → 让桌面应用访问相机** 打开。
4. 前 **10 秒** 是预热期（`WARMING UP`），攒够约 10 秒连续信号后开始计算。
5. 参考心率对照有两种方式（只作显示对照，绝不参与心率算法）：
   - **方式 A（推荐，全自动）：蓝牙直连心率带（Web Bluetooth）**
     - 点心率下方 **Connect HR Strap (BLE)** 按钮，Edge 会弹出蓝牙设备列表，选中你的标准心率带配对。
     - 连上后右侧会实时显示 `BLE strap: XX bpm · rPPG diff: +Y bpm`（并标明参考值是几秒前更新的；超过 8 秒没收到新广播会自动视为过期，不拿旧数比）。再点一次按钮或点 `Disconnect strap` 断开。
     - **如果列表里找不到你的心率带**：绝大多数心率带同一时间只允许一个蓝牙主机连接。请先在手机 iGPSPORT App 里断开心率带的蓝牙连接、关掉码表与心率带的配对（或关闭码表蓝牙广播），并把心率带戴在身上（或打湿电极并触碰到皮肤）把它唤醒。如果它只支持 ANT+、不支持 BLE 广播，浏览器就连不上，这时用方式 B 的血氧仪。
     - 必须使用 Edge / Chrome 打开 `http://127.0.0.1:8765/`（本机回环地址属于安全上下文，支持 Web Bluetooth），并确保 Windows 蓝牙开关已打开、Windows 蓝牙支持服务（`bthserv`）正在运行。
     - 关于 **iGPSPORT BSC100S 码表**：它的骑行数据靠蓝牙同步到手机 App，USB 口实测在电脑上不枚举为 U盘（主要用于充电），所以码表本身不作为本网页的数据中转。若以后想拿历史心率数据，可以在 iGPSPORT App 里导出骑行的 `.fit` / `.tcx` 文件。
   - **方式 B（手动）：** 把指夹血氧仪读数填进左下 **Oximeter PR** 框，右侧会出现一行差值对照（手动值不是同步测量的，只当参考）。

---

## 4. 界面指标怎么读

| 标签 / 指标 | 含义与判断标准 |
|---|---|
| 心率大字 + 右上角徽章 | `WARMING UP`（蓝，攒数据）；`GOOD`（绿，锁定且信号稳）；`FAIR`（黄，在跟踪但信号中等）；`HOLDING`（黄，短暂信号抖动，正在保持上一次锁定值，最多约 3.5 秒）；`LOW · WITHHELD`（红，未锁定或持续信号差，显示 `--` 不报假数） |
| 提示文字下方蓝字 `Signal source` | 当前用的是 **POS** 还是 **Green channel**（绿光）。算法每次捕获会比较 POS 和绿光两个信号的频谱信噪比，挑更干净的那个锁定——在暖色灯光下绿光常常比纯 POS 更稳 |
| `Signal window` | 当前内存缓冲的秒数（目标 12.0 s） |
| `Processing rate` | 实际处理采样率（Hz），一般应在 **12–16 Hz** 左右；若掉到 1–3 Hz 说明后台节流或摄像头被其他程序抢占 |
| `Skin coverage` | 三个 ROI 里符合肤色比例的有效像素占比，一般 **60%–95%** 较好；很低说明框偏了或被挡住 |
| `Peak concentration` | 主峰附近功率占整个 48–180 bpm 搜索带功率的比例（捕获阈值 ≥ 0.58） |
| `Spectral SNR` | 峰值频率功率与频段中位噪声功率的比值（dB，捕获阈值 ≥ 11 dB） |
| `Motion index` | 近 3 秒画面平均像素变化，**< 2** 比较稳，持续 **> 5.5** 会被判为晃动过大 |
| `Face green level` | 皮肤绿光平均亮度（0–255）：太暗（< 28）会被判 `too dark`；一般 80–190 比较合适 |

---

## 5. 常见问题速查

| 症状 | 原因与处理 |
|---|---|
| 双击 `.bat` 一闪而过 / 报 `No module named 'cv2'` | 旧版脚本用了 PATH 里没装 OpenCV 的 Python。已修复：重新双击新版 `run_webcam_app.bat` 即可；若仍不行，用方式 2 手动激活 Conda 再跑 |
| 报 `OSError: [WinError 10048]`（端口被占用） | 之前启动的 `server.py` 黑窗口还没关。找到并关掉它，或换 `--port 8766` |
| 点了 Start Camera 提示 Camera access failed | 摄像头正被 Zoom / 腾讯会议 / 另一个网页标签占用，先关掉它们再试；检查 Windows 相机隐私开关 |
| 预热后长时间 `LOW · WITHHELD` | 先看提示文字：`too dark` = 补正面光；`motion too high` = 少动；`skin ROI occluded` = 拉近或正对镜头；`below lock threshold` 且数值总差一截 = 光线方向不对（换正面柔光）或当前脉搏太弱，稍微调整脸的角度再看 |
| 页面看起来没更新代码 | 改过后端代码必须先在旧 CMD 按 `Ctrl+C` 停掉再重新启动 `python app\server.py`；只改了前端则浏览器按 `Ctrl+F5` 强制刷新缓存 |

---

## 6. 自检命令（改代码或怀疑环境坏了时）

```bat
conda activate rppg-toolbox
cd /d C:\max4877654\ERG4901-rPPG
python -m unittest discover -s tests -v
python app\server.py --self-test
```
第一条跑 7 个单元测试（信号精度、噪声拒报、锁定保持与掉锁、ROI 几何），第二条测试后端 HTTP 接口，不碰摄像头，几秒出结果。

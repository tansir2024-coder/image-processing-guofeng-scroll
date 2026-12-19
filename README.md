# 古画立体浏览 · Guofeng Scroll 3D (v8)

> 将中国古代山水画转化为高质量可交互立体场景：**离线精细预处理（复合深度 + 真深度遮挡感知 LDI + 原生分块 SDXL 遮挡补全）+ 实时 165 FPS Three.js 流式浏览**，支持原画 / 水墨深度 / 伪彩深度 / CLPD 语义一键切换、多渲染范式同屏卷帘对照、多历史版本一键切换复现，以及队友 `guhua-stereo-viewer` 完整部署对比。

---

## 1. v8 核心技术架构（真深度遮挡感知 LDI + 真色域渲染）

针对中国山水画特有的**散点透视 / 三远法**、**大片连续渐远湖面/云气（不可硬切）**与**前景山脊/垂柳/长桥尖锐遮挡（不可拉丝）**并存的难点，v8 放弃了 v5–v7 的固定阈值硬切片方案，重构为**真深度遮挡感知 Layered Depth Image (LDI)** 管线：

```text
极高清古画输入（4 幅博物馆公版真迹：千里江山图 / 沈周·亭柳图 / 溪山行旅图 / 早春图，支持自定义上传）
   │
   ├─[1] v8 复合深度引擎（pipeline/v8/depth_engine.py）
   │    ├─ 无偏 Marigold Depth v1.1 : 绘画域全局纵深主干 + 横卷散点透视零均值防漂移对齐
   │    ├─ 故宫 CLPD SegFormer-B5   : 微调 14 类山水语义（山/水/天/云/树/亭/桥/舟/石/瀑）+ 装裱白框识别
   │    ├─ 掩码多尺度 DA3MONO-Large : 仅在实体山石/松树/建筑上做正相关性拟合，注入 1008px 原生微山脊细节
   │    ├─ 古画先验精修             : 2D 单调平滑岸线水面 / 天空与上方孤立御印题跋锁定 / 树冠落地校验 + 暗墨细枝抠像
   │    └─ CUDA 联合双边边缘吸附    : ~5.6Mpx 高分 1px 笔触轮廓吸附，连续湖面与淡墨远山保持丝滑连续
   │
   ├─[2] 真深度遮挡感知 LDI 切分（pipeline/v8/ldi_layers.py · K=5~6 层）
   │    ├─ 每层保留真实连续深度 z = (D(x,y) - 0.5) * s，彻底消除平远湖面/坡地台阶割裂
   │    ├─ Type-1 连续过渡区（|ΔD| < 0.055）: 12px 原画真像素等深无缝重叠，零补全、零接缝
   │    └─ Type-2 真实遮挡边缘（|ΔD| ≥ 0.055）: 前景深度外扩 16px 防网格下陷 + 0.55px 锐利实心裁切；
   │                                           背景按 ΔD 自适应生成 24~58px 视角受限隐藏带
   │
   └─[3] 遮挡带生成式补全 + 超清流式（pipeline/v8/runner_v8.py + pipeline/generative_inpaint.py）
        ├─ 仅对 Type-2 真实遮挡隐藏带执行：纯净上下文 LaMa → 1:1 原生 768px 分块 SDXL-Inpainting 1.0
        ├─ 水面/山石双提示词路由（垂柳/长桥背后补平滑古绢宣纸水面，山脊背后补宋明皴法山石）+ 4 层拉普拉斯融合
        └─ 同步导出 1920~2048px 流式超清贴图 + 高频笔墨残差，拉近放大动态补强画质
           │
           ▼
   Three.js 165 FPS 真色域（Linear↔sRGB）视口流式渲染引擎（web/src/shaders.js + sceneEngine.js）
     · 4 范式一键切换：真深度 LDI（默认） / 苹果立牌 / 2.5D 硬切 / 单层连续网格(拉丝对照)
     · 多历史版本同页复现（v6 → v7-Iter1 → v7-Iter2 → v7 切片版 → v8 最新版）+ 队友方案一键查看
```

### 队友方案部署与融合（`tpuyoung123/guhua-stereo-viewer`）
- 完整集成队友仓库 [`guhua-stereo-viewer`](https://github.com/tpuyoung123/guhua-stereo-viewer) 至 [third_party/guhua_stereo/](third_party/guhua_stereo/) 与 [teammate_runner.py](pipeline/teammate_runner.py)，前端顶栏点击 **`🤝 队友方案`** 即可一键查看队友三层立体展台、侧视图、SlimSAM 分割及实时交互视差，并支持对当前主画作现场运行对比。
- 队友的 `InkPrior` / `VoidPrior` / `SLIC 触地点定序` 均已解耦为可独立开关的叠加模块（[teammate_modules.py](pipeline/depth_methods/teammate_modules.py)、[composable.py](pipeline/depth_methods/composable.py)）。

### 故宫 CLPD 14 类山水语义微调（SegFormer-B5）
基于 `SegFormer-B5 (ADE20K 640×640)` 在故宫博物院 **CLPD 数据集**（`Rane7/CLP_dataset`，2,000 训练 / 207 验证）本地 RTX 4060 FP16 微调 12 轮（[train_clpd_segformer.py](scripts/train_clpd_segformer.py)）：
- **最佳验证集指标**：15 类整体 `mIoU = 42.88%`，像素准确率 `70.02%`
- **关键山水类别 IoU**：树木 `70.93%` ｜ 水面 `68.62%` ｜ 山体 `64.11%` ｜ 房屋亭台 `53.56%` ｜ 天空 `52.63%` ｜ 云雾 `41.73%` ｜ 长桥 `29.03%`

---

## 2. 快速复现（Quick Start）

### 1) 安装依赖
```bash
# Python 依赖（推荐 PyTorch CUDA 12.x 环境）
pip install -r requirements.txt

# 安装 Depth-Anything-3 代码库（务必加 --no-deps 避免降级 PyTorch/NumPy）
pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git

# 前端构建
cd web
npm install
npm run build
cd ..
```

### 2) 拉取模型权重并离线烘焙 4 幅名画
```bash
# 从 ModelScope 国内镜像 + GitHub Release 自动断点续传拉取全部 v8 权重（~11.4 GB）：
#   Marigold Depth v1.1 + DA3MONO-Large + SDXL-Inpainting 1.0 + Big-LaMa + RealESRGAN + 微调 CLPD SegFormer-B5
python scripts/download_models.py

# 若尚未下载 4 幅博物馆原画，先运行 sample 准备脚本拉取原图；随后执行全量 v8 离线烘焙：
python scripts/bake_v8_all.py

# （可选）一键烘焙队友 guhua-stereo-viewer 展示素材：
python scripts/bake_teammate_showcase.py
```

### 3) 启动演示系统
```powershell
# PowerShell 一键启动（FastAPI 后端 + 静态前端单端口托管）
.\start.ps1
# 浏览器访问 http://127.0.0.1:8000
```

---

## 3. 实测性能（RTX 4060 Laptop 8GB + CUDA 12.8）

| 内置博物馆公版真迹 | 原始分辨率 | v8 LDI 配置 | 离线烘焙耗时 | 峰值显存 | 前端实时帧率 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **《千里江山图 · 长桥青绿长卷》**（北宋 · 王希孟） | `7496 × 1600` | 4 分区 · 6 层真深度 LDI + 分块 SDXL | 468.2 s | **5373 MB** | **165 FPS** |
| **《亭柳图 · 湖亭垂柳对照》**（明 · 沈周） | `3840 × 2531` | 1 分区 · 5 层真深度 LDI + 水面/山石双提示词 SDXL | 192.1 s | **5373 MB** | **165 FPS** |
| **《溪山行旅图 · 高远水墨巨轴》**（北宋 · 范宽） | `2809 × 5633` | 2 分区 · 6 层真深度 LDI + 分块 SDXL | 224.5 s | **5373 MB** | **165 FPS** |
| **《早春图 · 三远烟壑云林》**（北宋 · 郭熙） | `4272 × 6240` | 1 分区 · 6 层真深度 LDI + 分块 SDXL | 262.5 s | **5373 MB** | **165 FPS** |

> 离线烘焙完成后，所有场景交互（长卷平移漫游、±24° 旋转俯仰、3.8× 流式超清缩放、左右卷帘实时对照、爆炸分层与 60FPS 视频录制）均在浏览器 WebGL 端以 **165 FPS** 零延迟运行。

---

## 4. 目录结构

```text
final-project-guofeng-scroll/
├── pipeline/
│   ├── v8/                        # v8 主力管线（真深度遮挡感知 LDI）
│   │   ├── depth_engine.py        # Marigold v1.1 + CLPD + 掩码多尺度 DA3 + 古画先验 + CUDA 边缘吸附
│   │   ├── ldi_layers.py          # Type-1 连续无缝重叠 / Type-2 真实遮挡撕裂与隐藏带提取
│   │   └── runner_v8.py           # v8 全流程离线烘焙与 manifest(v8) 导出
│   ├── depth_methods/             # 可组合深度库（DA3 / Marigold / CLPD / 队友先验 / DAV2 / DepthPro）
│   ├── generative_inpaint.py      # 原生 1:1 分块 SDXL-Inpainting 1.0 + 水面/山石双路由 + 拉普拉斯融合
│   ├── inpainting.py              # Big-LaMa 结构打底 + OpenCV Telea 对照组
│   ├── adaptive_layering.py       # 历史 v5–v7 自适应分层管线
│   ├── teammate_runner.py         # 队友 guhua-stereo-viewer 一键调度与展示封装
│   └── superres.py                # RealESRGAN 局部 ROI 实时超分与宣纸肌理
├── third_party/guhua_stereo/      # 队友 guhua-stereo-viewer 核心模块
├── server/app.py                  # FastAPI 后端（场景/多版本历史/上传 v8 预处理/ROI 超分/队友接口）
├── web/                           # Vite + Three.js + GLSL 165 FPS 真色域流式浏览与对照台
├── scripts/
│   ├── download_models.py         # ModelScope 断点续传一键拉取全部 v8 权重
│   ├── bake_v8_all.py             # 一键烘焙全部 4 幅博物馆名画（v8）
│   ├── bake_teammate_showcase.py  # 一键烘焙队友方案展示素材
│   ├── train_clpd_segformer.py    # 故宫 CLPD 14 类 SegFormer-B5 微调脚本
│   └── verify_e2e.py              # 端到端接口自检
├── start.ps1
└── requirements.txt
```

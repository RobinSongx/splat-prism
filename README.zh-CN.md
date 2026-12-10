<div align="center">

<h1>◆ 析光 · SplatPrism</h1>

<p><strong>基于原生 WebGPU + WGSL 的 3D Gaussian Splatting 混合现实工作台与渲染诊断实验室</strong></p>

<p>
  零 3D 引擎依赖，零第三方解码库。纯原生 WebGPU 与 WGSL 驱动，全分辨率支持 100 万–300 万+ 高斯渲染，
  集成双向 MR 深度遮挡、在线 Cubemap 球谐光照估计、120 Hz 语义联动刚体物理与零刷新中英文实时切换。
</p>

<p>
  <a href="https://splat-prism.vercel.app">
    <img src="https://img.shields.io/badge/Live_Demo-splat--prism.vercel.app-6366f1?style=for-the-badge" alt="在线体验" />
  </a>
  <img src="https://img.shields.io/badge/Engine-Native_WebGPU_%C2%B7_WGSL-0ea5e9?style=for-the-badge" alt="Native WebGPU WGSL" />
  <img src="https://img.shields.io/badge/3D_Deps-Zero_Engine-10b981?style=for-the-badge" alt="零 3D 引擎依赖" />
  <img src="https://img.shields.io/badge/Scale-1M%E2%80%933M%2B_Splats-18181b?style=for-the-badge" alt="百万级全量高斯" />
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge" alt="MIT License" />
  </a>
</p>

<p>
  <strong><a href="https://splat-prism.vercel.app">打开在线体验</a></strong>
  &nbsp;·&nbsp;
  <a href="#核心亮点">核心亮点</a>
  &nbsp;·&nbsp;
  <a href="#内置演示预设">内置预设</a>
  &nbsp;·&nbsp;
  <a href="#实时诊断视图">诊断视图</a>
  &nbsp;·&nbsp;
  <a href="#支持格式与自动适配">支持格式</a>
  &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
  &nbsp;·&nbsp;
  <a href="#架构与性能工程">架构概览</a>
  &nbsp;·&nbsp;
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

</div>

---

<p align="center">
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset1-mr-occlusion.png" width="49%" alt="预设 01：3DGS 深度遮挡、双向阴影与 120 Hz 刚体物理" /></a>
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset2-lighting-probe.png" width="49%" alt="预设 02：实时 64x64x6 Cubemap 到 L2 球谐与主光源探针" /></a>
</p>
<p align="center">
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset3-semantic-slice.png" width="49%" alt="预设 03：1:1 语义隐藏与全息空间剖切" /></a>
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/debug-occlusion-xray.png" width="49%" alt="诊断视图：遮挡 X-Ray 透视被真实 3DGS 遮挡的虚拟体" /></a>
</p>

<p align="center">
  <em>点击任意预览图即可直达 <a href="https://splat-prism.vercel.app">splat-prism.vercel.app</a> 在线体验 — 原生 WebGPU Retina 2× DPR 实时渲染，支持直接拖入 <code>.ply</code>、<code>.splat</code>、<code>.spz</code> 或 <code>.sog</code> 外部扫描。</em>
</p>

---

## 核心亮点

- **百万级原生 WebGPU，零引擎包袱** — 直接基于 WebGPU 与 WGSL 构建，不引入 Three.js、Babylon.js 或外部解压库，完整生产包仅约 `67 KB` gzip。采用 32-byte 紧凑 `SplatRaw` / `ProjectedSplat` 显存布局、IEEE-754 `f16` RGB 交织 SH 0–3 阶存储、4-Pass 4-bit POPCNT（`countOneBits`）GPU 基数排序，并自动协商最高 1 GB GPU Storage Buffer 限额，结合 Mip-Splatting EWA 不透明度补偿，实现 **100 万–300 万+** 高斯全量不抽稀渲染。
- **双向 MR 深度遮挡与 120 Hz 语义物理** — 虚拟 Cook-Torrance GGX PBR 网格与现实 3DGS 逐高斯深度混合测试，支持 `3DGS 深度` / `环境网格` / `关闭` 三种遮挡模式即时对照；内置 120 Hz TypeScript 刚体物理求解器，与场景支撑平面及语义代理碰撞盒保持 1:1 实时同步。
- **在线 Cubemap → L2 球谐光照与双向阴影** — 从可移动 3D 探针实时捕获 `64×64×6` 浮点 Cubemap，通过 WGSL Compute 立体角加权归约输出 L2 球谐 9 阶辐照度系数与主光源方向、颜色和阴影强度，实时驱动镜面反射、漫反射 IBL、3DGS 深度重建 Shadow Catcher 以及现实→虚拟双向阴影。
- **全格式零配置导入与炭黑 3D 工作室界面** — 直接拖入 `.ply`、`.splat`、`.spz`（v1–v3）或 `.sog`（v1–v3）文件，通过 32 MB 分块流式解码、离群鲁棒归一化、RANSAC 主平面检测、零 GC 体素分组与一键垂直翻转完成自动适配；配备可搜索左侧大纲、手风琴检查器、实时交互 3D XYZ 方向 Gizmo 与零刷新 **中文 / EN** 实时切换。

---

## 内置演示预设

启动即载入 119K 高斯 `Studio Desk` 室内场景，可通过顶部悬浮胶囊或快捷键 `1`–`3` 一键切换三组典型 MR 场景：

| 预设 | 快捷键 | 演示能力 | 推荐交互 |
| :--- | :---: | :--- | :--- |
| **01 · 遮挡与物理** | `1` | 3DGS 逐高斯深度遮挡、120 Hz 刚体碰撞、木质支架双向阴影 | 切换遮挡模式（`3DGS 深度` / `环境网格` / `关闭`）、开启 `遮挡 X-Ray`，或点击场景表面 / 按 `Space` 投放虚拟体 |
| **02 · 光照探针** | `2` | 异步 `64×64×6` Cubemap 采样、GPU L2 球谐与主光估计、铬/陶瓷/铜材质对照 | 切换至 `探针` 工具点击场景任意位置迁移探针，或开关 `实时光照与阴影` 观察前后对比 |
| **03 · 语义与剖切** | `3` | 64 类动态语义状态缓冲、1:1 碰撞体联动、全息空间平面剖切 | 点击语义列表的眼睛/聚焦图标切换显隐与独显，拖动 `Y 轴偏移` 唤醒静止刚体，或控制剖切面自动扫掠播放 |

---

## 实时诊断视图

在右侧可折叠 **渲染与调试** 面板中可实时切换 7 种渲染与算法诊断通道，左下角遥测胶囊支持展开查看基于 WebGPU `timestamp-query` 的分阶段 GPU 耗时：

| 视图 | GPU 通道 / Pass | 诊断用途 |
| :--- | :--- | :--- |
| **MR 融合** | Pass 2B + 4A + 5 | 完整混合现实合成画面，包含深度遮挡、双向阴影与 ACES / 照片色调映射 |
| **深度图** | Pass 4A (`depthAccum`) | 线性视空间累积深度的 Turbo 伪彩可视化，支持滑块调节深度上限 |
| **遮挡 X-Ray** | Pass 2B + 4B | 以高对比斜纹透视标出被现实 3DGS 遮挡的虚拟几何区域，用于校验深度边界 |
| **碰撞网格** | Pass 6 Gizmos | 叠加显示语义代理平面、包围盒线框与实时刚体接触法线 |
| **语义掩码** | Pass 4B (`r32uint`) | 按类别着色的硬核心语义分割缓冲，直接支撑 O(1) GPU 像素级拾取 |
| **光照探针** | Pass 0 + 6 | 可视化 3D L2 球谐辐照度光球、主光源方向射线与底部 6 面 Cubemap 实时预览条 |
| **过绘热力图** | Pass 4A (`overdraw`) | 逐像素高斯覆盖密度热力图，用于定位高过绘区域与光栅化开销 |

---

## 支持格式与自动适配

所有格式解析器均采用零外部依赖 TypeScript 实现，基于浏览器原生 Web Streams 与非预乘 WebGL 无损读取：

| 格式 | 规范与版本 | 球谐阶数 | 解码链路 |
| :--- | :--- | :---: | :--- |
| **`.ply`** | 标准二进制小端 INRIA 3DGS（支持可选 `semantic_id`） | `0 – 3` | 32 MB 分块流式读取；对齐快速路径；在 GPU 缓冲上限内全量不抽稀 |
| **`.splat`** | 标准 32-byte/splat 紧凑二进制 | `0` | 32 MB 分块流式读取 |
| **`.spz`** | Niantic / Scaniverse / World Labs v1、v2、v3 | `0 – 3` | 原生 `DecompressionStream('gzip')`、24-bit 定点坐标、v2/v3 四元数解码 |
| **`.sog`** | PlayCanvas SuperSplat v1、v2、v3 ZIP 归档 | `0 – 3` | 纯 TS ZIP（`stored` / `deflate-raw`）+ WebGL 位精确非预乘 WebP/PNG 读取 |
| **`.meta.json`** | 可选伴随元数据（与模型文件一同拖入） | — | 预设 `worldTransform`、`semantics`、`proxyColliders`、`defaultCamera`、`defaultLightProbe` |

> [!TIP]
> **无元数据扫描自动适配与坐标系修正**：拖入无 `.meta.json` 的外部扫描后，系统自动执行 p2–p98 离群鲁棒归一化、RANSAC 主平面提取、零 GC 26 邻域体素连通域分组与异步光照探针估计。如遇 COLMAP 或 SuperSplat 扫描上下倒置，点击左上角独立悬浮的 **垂直翻转** 图标（`⇅`）即可绕 X 轴精确旋转 180°（同步翻转位置、四元数与 `f16` SH 1–3 符号位）并自动重建碰撞体与光照。

---

## 交互快捷键与元数据规范

### 键盘与鼠标操作

| 输入 | 功能 |
| :--- | :--- |
| `1` `2` `3` | 切换内置预设（`遮挡与物理` / `光照探针` / `语义与剖切`） |
| `左键点击` | 执行当前交互工具（`投放` / `拾取` / `探针`） |
| `左键拖拽` | 环绕旋转视角 |
| `右键拖拽` 或 `Shift + 拖拽` | 平移视角 |
| `滚轮` | 缩放视角 |
| `W` `A` `S` `D` / `Q` `E` | 水平 / 垂直漫游相机 |
| `Space` | 快捷投放当前选中的虚拟 PBR 物体 |
| `R` | 重置相机视角 |
| `拖放文件` | 导入 `.ply` / `.splat` / `.spz` / `.sog`（可同时附带 `.meta.json`） |

<details>
<summary><strong>可选 <code>.meta.json</code> 伴随元数据格式示例</strong></summary>

将 `.json` 文件与 3DGS 扫描一同拖入视口，可指定精确世界变换、语义类别名称与代理碰撞几何：

```json
{
  "worldTransform": {
    "scale": 1.0,
    "rotationEulerDeg": [180, 0, 0],
    "translation": [0, 0.15, 0]
  },
  "defaultCamera": {
    "target": [0, 0.2, 0],
    "yaw": 0.4,
    "pitch": 0.35,
    "distance": 1.8
  },
  "defaultLightProbe": [0, 0.3, 0],
  "semantics": [
    { "id": 0, "name": "背景与地面", "color": "#6b8fb8" },
    { "id": 1, "name": "桌面物体", "color": "#f28547" }
  ],
  "proxyColliders": {
    "planes": [
      { "semanticId": 0, "point": [0, 0, 0], "normal": [0, 1, 0], "halfExtents": [1.5, 1.5] }
    ],
    "boxes": [
      { "semanticId": 1, "center": [0.2, 0.1, 0], "halfExtents": [0.08, 0.1, 0.08] }
    ]
  }
}
```

</details>

---

## 快速开始

### 环境要求

- **Node.js** `20+`
- 支持 WebGPU 的现代桌面浏览器：**Chrome / Edge `113+`** 或 **Safari `26+`**（需开启 WebGPU）

### 本地运行

```bash
git clone https://github.com/RobinSongx/splat-prism.git
cd splat-prism
npm install
npm run dev
```

在支持 WebGPU 的浏览器中访问 `http://localhost:5173`。

### 测试与构建

```bash
npm test          # 运行全部 9 组 Vitest 单元测试（共 45 项）
npm run typecheck # 严格 TypeScript 类型检查（tsc --noEmit）
npm run build     # 构建生产静态包 -> dist/（约 67 KB gzip）
npm run preview   # 本地预览生产构建产物
```

> [!NOTE]
> `npm run build` 在 `dist/` 中输出完全自包含的纯静态产物，零外部字体、零 CDN 与零运行时资源请求，可直接部署至 Vercel、Netlify、Cloudflare Pages 或任意静态托管服务。

---

## 架构与性能工程

SplatPrism 采用 7-Pass 原生 WebGPU 渲染管线：**Pass 0** 仅在加载场景或移动光照探针时异步执行以保证首帧零阻塞，**Pass 4B** 仅在开启 `遮挡 X-Ray`、`语义掩码` 或触发点击拾取时按需运行。

```mermaid
flowchart TB
    P0["Pass 0 (异步): 64x64x6 Cubemap 捕获 -> WGSL L2 球谐与主光源归约"]
    P1A["Pass 1A: Virtual Shadow Map (1024x1024 depth32float)"]
    P1B["Pass 1B: Real Proxy Shadow Map (512x512, 按语义动态同步)"]
    P2A["Pass 2A (可选): Proxy Depth Pre-Pass (A/B/C 遮挡对照模式)"]
    P2B["Pass 2B: Virtual Cook-Torrance GGX PBR (L2 SH + Cubemap IBL + 双向阴影)"]
    P3["Pass 3: 3DGS Compute 预处理 (32B SplatRaw + f16 SH + Mip-Splatting EWA) + 4-Pass 4-bit POPCNT 基数排序"]
    P4A["Pass 4A: 3DGS MRT 混合光栅化 (splatColor + linear viewZ depthAccum + overdraw)"]
    P4B["Pass 4B (按需): 3DGS 核心硬深度 + r32uint 语义 ID (X-Ray / 语义掩码 / O(1) GPU 拾取)"]
    P5["Pass 5: 全屏合成 + 深度重建 Shadow Catcher + 7 种诊断视图 + 色调映射"]
    P6["Pass 6: 3D 诊断 Gizmos (碰撞线框 / 接触法线 / L2 球谐光球 / 主光射线 / 剖切框)"]

    P0 -.-> P1A & P1B & P2B & P5
    P1A --> P2B & P5
    P1B --> P2B
    P2A --> P2B
    P2B --> P4A & P5
    P3 --> P4A & P4B
    P4A --> P5
    P4B --> P5
    P5 --> P6
```

### 显存与性能设计

- **极致紧凑的显存布局**：`SplatRaw` 与 `ProjectedSplat` 均压缩至 **32 字节/高斯**（200 万高斯单缓冲仅 64 MB）；高阶 SH 1–3 以 RGB 交织 IEEE-754 `f16` 对存储（每高斯 `5 / 12 / 23` 个 `u32`，200 万 SH3 仅占 184 MB），依托核心 WGSL `unpack2x16float`，无需任何可选着色器扩展。
- **4-Pass 4-bit POPCNT GPU 基数排序**：对 16-bit 对数深度键分 4 轮、每轮 16 桶排序，利用 `countOneBits` 与 512 B 工作组位图、L2 驻留分块偏移表及缓存 BindGroup 实现零 CPU 回读的高吞吐排序。
- **流式上传与设备生命周期安全**：百万级缓冲按 8 MB / 16 MB 分块写入 GPU，避免峰值内存翻倍；页面卸载（`pagehide` / `beforeunload`）与 Vite HMR 释放时自动执行 `context.unconfigure()` 与 `GPUDevice.destroy()`。
- **色彩保真管线**：外部 `.ply` / `.splat` / `.spz` / `.sog` 扫描在预处理阶段解码 sRGB → 线性空间，合成阶段启用照片级色调曲线还原真实曝光与对比度；内置 HDR `Studio Desk` 则保留 ACES 电影色调映射。

### 目录结构

```text
splat-prism/
├── index.html                      # 入口 HTML 与拖放遮罩层
├── LICENSE                         # MIT 开源协议
├── README.md / README.zh-CN.md     # 中英双语产品文档
├── docs/screenshots/               # 原生 WebGPU 实拍截图
├── src/
│   ├── main.ts                     # 启动入口、热重载/卸载 GPU 清理与非 WebGPU 降级页
│   ├── styles/app.css              # 炭黑无彩色 3D 工作室 UI 与微动效 Token
│   ├── math/                       # 右手系 Y-up WebGPU [0,1] 矩阵、四元数与 L2 球谐
│   ├── camera/                     # 阻尼 Orbit / Pan / Zoom / WASD 相机
│   ├── physics/                    # 程序化 PBR 几何与 120 Hz 刚体碰撞求解器
│   ├── scene/
│   │   ├── studioDeskGenerator.ts  # 确定性 119K Studio Desk 场景生成器（6 语义分组）
│   │   ├── plyLoader.ts            # 32 MB 分块流式 .ply / .splat 加载器
│   │   ├── spzLoader.ts            # 零依赖 Niantic .spz（v1–v3 + Gzip）解码器
│   │   ├── sogLoader.ts            # 零依赖 PlayCanvas .sog（v1–v3 ZIP + WebGL WebP）解码器
│   │   └── autoOnboarding.ts       # 离群归一化、RANSAC 主平面、体素分组与 X-180 翻转
│   ├── gpu/
│   │   ├── context.ts              # WebGPU 适配器/设备初始化（最高 1 GB）与时间戳封装
│   │   ├── buffers.ts              # 32B SplatRaw / ProjectedSplat 与 f16 SH 打包
│   │   ├── radixSort.ts            # 纯 WGSL 4-Pass 4-bit POPCNT 稳定基数排序
│   │   ├── lightProbe.ts           # Pass 0 64x64x6 Cubemap 捕获与 SH / 主光归约
│   │   ├── renderer.ts             # 7-Pass MR 渲染器、分块上传与按需 GPU 拾取
│   │   └── shaders/                # 7 个纯手写 WGSL 计算、光栅化与合成着色器
│   └── app/
│       ├── controller.ts           # 渲染循环、射线交互路由与场景生命周期管理
│       ├── gizmo.ts                # 60 FPS 3D XYZ 方向 Gizmo 投影与轴向对齐
│       ├── hud.ts                  # 可搜索大纲、浮动工具栏、手风琴检查器与 Gizmo
│       ├── i18n.ts                 # 零刷新 中 / EN 双语词典与本地偏好持久化
│       ├── icons.ts                # 零依赖 24x24 内联 SVG 图标集
│       └── presets.ts              # 内置三组 MR 演示预设
└── tests/                          # 9 组 Vitest 单元测试（共 45 项）
```

---

## 开源协议

基于 [MIT License](./LICENSE) 开源。

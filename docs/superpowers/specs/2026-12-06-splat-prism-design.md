# 析光 · SplatPrism 设计文档

> **项目定位**：纯手写 Native WebGPU + WGSL 的混合现实（MR）× 3D Gaussian Splatting（3DGS）虚实融合沙盒与算法可视化研发工具
> **英文全称 / 仓库名**：`SplatPrism` / `splat-prism`（[建议默认] 独立建仓于 `/Users/robin/code/splat-prism`，审批通过后再初始化）
> **标语**：*Split the splat. Blend the real.*
> **日期**：2026-12-06

---

## 1. 意图与背景（Intent & Why）

本项目服务于两个高度重合的核心目标：

1. **精准对标 PICO「渲染技术研发工程师（XR/MR）」JD 的核心技术能力**：
   - 作者已拥有从零用 C++/CUDA 手写的 [3DGaussianRenderer](file:///Users/robin/code/3DGaussianRenderer)，证明了底层 3DGS 光栅化与 GPU 并行优化能力。
   - 本项目进一步向上突破，补齐简历中最具区分度的 **“3DGS × 空间感知融合渲染”** 与 **“算法可视化研发工具”** 拼图，在一个紧凑闭环内同时落地 JD 5 项职责中的 4 项：
     - **JD #1**：基于环境网格的遮挡和碰撞检测；
     - **JD #3**：基于环境光和主光源估计的虚实光照与阴影融合；
     - **JD #4**：基于 WebGPU Compute Shader 的 3DGS 光场体渲染；
     - **JD #5**：基于语义模型的编辑、隐藏与空间切割渲染；
     - **JD 总职责**：面向研发调试的多通道算法可视化面板与 GPU 耗时统计。
2. **个人主页（如 `ruchao.me`）的高辨识度在线作品**：
   - 作为零安装纯静态 Web 应用部署，面试官或访客点开网页 **2 秒内即可直接上手交互**：向真实感 3DGS 桌搭里投放虚拟 PBR 物体观察真实遮挡、碰撞弹跳、借光阴影，拖动光照探针或剖切面，并一键切换 7 种图形学调试视图。

---

## 2. 目标、非目标与反目标

### 2.1 核心目标（MVP 最小闭环）

1. **纯 Native WebGPU + WGSL 3DGS 渲染管线（零 3D 引擎依赖）**：
   - WGSL Compute Shader 实现视锥剔除、语义/剖切过滤、3D→2D 协方差投影与球谐（SH 0–3 阶）求值；
   - 全 GPU **2-Pass 8-bit Radix Sort**（基于 16-bit 量化深度键）完成每帧从后向前排序，零每帧 CPU 回读；
   - 实例化定向四边形（Instanced Quad + `drawIndirect`）渲染，同时产出融合画面、逐像素 3DGS 连续深度、过绘密度热力图与精确语义 ID。
2. **双向虚实深度遮挡 + 环境代理网格碰撞（JD #1 + #4）**：
   - 支持 **3 种遮挡模式一键对比**：`3DGS 精确逐高斯深度遮挡` vs `环境代理网格（Proxy Mesh）遮挡` vs `关闭遮挡`；
   - 轻量确定性刚体物理求解器，支持虚拟 PBR 物体在桌面/书堆等环境代理网格上弹跳、滚动与互相碰撞。
3. **基于 3DGS 场景的实时环境光、主光源估计与双向阴影（JD #3）**：
   - 从 3DGS 空间内的可移动光照探针（Light Probe）位置在线渲染 `64×64×6` 浮点 Cubemap；
   - WGSL Compute 归约计算 **L2 球谐环境光（9 阶 RGB 系数）** 与 **主光源方向/颜色/强弱比**；
   - 驱动虚拟 PBR 物体的漫反射 IBL + 镜面反射，并实现 **虚实双向阴影融合**：
     - **虚拟 → 现实**：通过基于 3DGS 深度重建的屏幕空间 Shadow Catcher 将虚拟物体的 PCF 软阴影实时投射到现实 3DGS 表面（含外部拖入的 `.ply`/`.splat`）；
     - **现实 → 虚拟**[建议默认]：通过独立的轻量现实代理网格阴影贴图（仅作用于虚拟 PBR 物体，绝不重复压暗已自带光照的 3DGS），让虚拟球滚进木质支架下方或陶瓷杯阴影区时自然受阴影遮蔽。
4. **语义模型编辑与空间剖切渲染（JD #5）**：
   - 点击屏幕任意位置，基于 GPU 语义 ID 缓冲与深度精确拾取现实物体：支持 **隐藏/恢复（现实物体“点消”+ 原位虚拟替换）**、**孤立查看**、**高亮/染色**、**语义组位移**；
   - [建议默认] **语义编辑与物理/遮挡/阴影全联动**：隐藏、孤立或位移某语义类别时，其对应的环境代理子网格同步禁用或平移，自动唤醒上方静止刚体，同步更新 `Env Proxy Mesh` 遮挡、`Real Occluder` 阴影与调试线框；
   - 支持 **任意平面剖切（Clip Plane）** 与 **包围盒剖切（Clip Box）**，切面边缘渲染发光全息扫描高亮线，且支持按语义类别豁免或限定剖切；[建议默认] 空间剖切默认**仅作用于现实 3DGS 层**，保持虚拟 PBR 物体与物理支撑面完整（避免切面扫过时虚拟体变空壳或刚体坠落虚空）。
5. **算法可视化研发工具面板 + 一键演示剧本**：
   - 7 种实时调试视图：`MR Final`、`3DGS Depth`、`Occlusion X-Ray`、`Env Collision Mesh`、`Semantic Mask`、`Lighting Probe`、`Overdraw Heatmap`；
   - WebGPU `timestamp-query` 分阶段耗时监控（Preprocess / Radix Sort / Virtual PBR / Splat Raster / Composite，不支持该特性的环境优雅降级到 CPU 帧耗时）；
   - 3 个面向个人主页访客的 **一键演示剧本**，30 秒展示完整亮点。
6. **开箱即用内置场景 + 任意外部 `.ply`/`.splat` 拖入闭环**：
   - 内置一个秒开加载的精调室内桌搭 3DGS 场景（无需外网下载即完整体验全部功能）；
   - 支持拖入标准 INRIA 3DGS 二进制 `.ply` 与 32-byte `.splat` 文件，并自动完成地面平面估计、粗碰撞代理生成、光照估计与基础语义分组。

### 2.2 非目标（Non-Goals）

- 不做 3DGS 训练、COLMAP/SfM 重建或移动端拍照采集端。
- 不做 WebGL2 兼容回退实现（由用户明确选定纯 WebGPU；在不支持 WebGPU 的浏览器展示优雅的兼容提示页与功能说明）。
- 本仓库不包含 Unity/UE 插件工程（但渲染 Pass 划分刻意与 Unity URP `ScriptableRenderFeature` 保持概念对齐，便于后续需要时移植）。
- MVP v1 不包含 4DGS 时序形变回放（GPU 缓冲区布局保持整洁，留作 v2 扩展）。
- MVP v1 不实现完整 glTF 2.0 骨骼动画与全套材质扩展（先用高质感程序化 PBR 几何体跑通闭环）。

### 2.3 反目标（Anti-Goals — 技术跑通也算失败的底线）

- **绝不能看起来像“彩色稀疏点云玩具”**：内置桌搭场景必须由高密度各向异性贴面高斯（约 100K–120K）构成，具备连贯表面、真实台灯方向光影、烘焙环境光遮蔽（AO）与清晰物体轮廓（如带把手的陶瓷杯、厚书堆、盆栽叶片、木纹桌面）。
- **绝不能出现遮挡错位或阴影漂浮**：世界坐标系、NDC 深度范围、阴影偏移与物理碰撞体必须严丝合缝，球落在桌面上时底部接触阴影与桌面高斯深度误差控制在厘米级以内。
- **绝不能做成密密麻麻挡住画面的丑陋调参页**：默认首屏必须有作品集质感，画布占满视口，右侧研发调试抽屉采用深色半透明玻璃态且支持一键折叠。

---

## 3. 约束与技术约定（Constraints & Conventions）

- **技术栈**：TypeScript 5.x + Vite + 原生 WebGPU API（`@webgpu/types`）+ 纯手写 WGSL；**零 3D 渲染引擎依赖**（不引入 Three.js / Babylon.js 等）；[建议默认] 界面采用纯轻量化 TypeScript + CSS 模块（零重型 UI 框架，控制首包体积极小、构建极快）。
- **坐标系与深度约定（全管线唯一真相源）**：
  - 世界空间：**右手系 Y-up**（`+X` 向右，`+Y` 向上，`+Z` 朝向观察者；相机默认看向 `-Z`）。
  - 透视投影与 WebGPU NDC：深度范围 **`[0, 1]`**（近平面 `z_ndc = 0`，远平面 `z_ndc = 1`），标准深度比较 `depthCompare: 'less'`。
  - 3DGS 深度与相机线性深度换算统一公式：`viewZ = -(viewMatrix * vec4(worldPos, 1.0)).z > 0`，`ndcZ = (clipPos.z / clipPos.w)`，全管线（虚拟 Mesh、3DGS 深度写出、Shadow Catcher 逆投影、Ray Pick）共享同一套 `viewProj` 与 `invViewProj`。
- **目标运行环境**：
  - 开发环境：macOS Apple Silicon（Node v22+，Chrome / Edge / Safari 26+ WebGPU）；
  - 性能目标：在 Apple Silicon（M1/M2/M3/M4）或主流独显桌面浏览器上，100K–200K 高斯达到 **≥ 60 FPS**（1080p/Retina DPR 上限 `min(devicePixelRatio, 2)`），内置场景从打开到可交互 **≤ 2 秒**。
  - **外部 `.ply` / `.splat` 高斯点数上限策略（用户已确认）**：单场景上限 **300,000（30 万）高斯**；当拖入文件超出 30 万时，导入器按视觉贡献度（`opacity × scale_volume` 重要性采样）自动抽稀至 30 万以内，并在界面弹出清晰提示（例如：`已自动抽稀：128 万 → 30 万高斯，以保障 WebGPU 60 FPS 与默认 128 MB 缓冲兼容`）。由此全部 GPU Storage Buffer 严格控制在 WebGPU 默认设备限额内，单级 Prefix-Sum 的 2-Pass Radix Sort 与探针实时拖拽均稳定流畅。
  - 静态部署：输出纯静态 `dist/`，可直接托管于 GitHub Pages / Vercel 或 `iframe` 嵌入个人主页。

---

## 4. 方案对比与决策记录（Approaches）

在确定当前方案前，我们评估并取舍了三个候选方向及两种底层技术栈：

### 4.1 产品方向取舍

| 候选方向 | 核心形态 | 主要权衡（Trade-offs） | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 A：SplatPrism（Web 端 3DGS-MR 融合沙盒）** | 浏览器交互沙盒，覆盖遮挡碰撞、光照阴影估计、3DGS、语义切割、多通道可视化 | 不直接产出 Unity 工程文件，但个人主页秒开体验极佳，一口气覆盖 JD 4/5 核心职责 | **已选定** |
| 方案 B：Unity URP 3DGS-MR 插件 | Unity `ScriptableRenderFeature` + ComputeShader 插件 + 视频展示 | 最贴引擎岗位原貌，但 Unity WebGL 包重且缺乏稳定 ComputeShader 支持，主页在线体验弱 | 放弃（留作后续补强） |
| 方案 C：SplatCut 语义切割与网格提取工具 | 复用 `splat-amber` 做 3DGS 切割与实体打印准备 | 侧重几何与编辑，对 JD #1（虚实遮挡碰撞）和 #3（环境光/主光阴影融合）体现偏弱 | 放弃 |

### 4.2 Web 实现技术栈取舍

- **WebGL2 vs WebGPU**：WebGL2 兼容设备更多，但缺少 Compute Shader，3DGS 排序需放 CPU/WebWorker 且在线 Cubemap→SH 归约受限；**选定 WebGPU**，在浏览器中完整实现 GPU 排序、光照归约与现代渲染管线，与已有 CUDA 渲染器形成双端技术闭环。
- **纯手写 Native WebGPU + WGSL vs Three.js WebGPU**：Three.js 开发外围设施快，但内部 Pass 抽象较重，定制 3DGS 混合深度缓冲、MRT 与 Shadow Catcher 易受框架束缚；**选定纯手写 Native WebGPU + WGSL**，完全掌控显存布局、管线同步与每行 Shader，最大化 PICO 渲染研发岗的技术展示纯度。

---

## 5. 核心系统架构与 WebGPU 渲染管线

### 5.1 GPU 数据布局（16 字节对齐 WGSL Structs）

为保证内存合并访问与零外部引擎耦合，场景数据以清晰分离的 Storage Buffer 组织：

1. **静态/半静态高斯基础数据（SoA / 紧凑分组）**：
   - `splatPosSemBuffer`：`array<vec4<f32>>`（`xyz` 世界坐标，`w` 为 `bitcast<f32>(semanticId)`）
   - `splatScaleOpBuffer`：`array<vec4<f32>>`（`xyz` 线性缩放，`w` 为 sigmoid 后的不透明度 `alpha`）
   - `splatRotBuffer`：`array<vec4<f32>>`（单位四元数 `xyzw`）
   - `splatShBuffer`：紧凑 `f16`（若设备不支持 `shader-f16` 则自动回退 `f32`）球谐系数缓冲，支持 SH 0–3 阶（内置场景可用 SH0–SH1 保持秒开与低显存，拖入的 `.ply` 完整支持至 SH3）。
2. **语义编辑状态表与环境代理子网格（`SemanticClassState` + `ProxyGroup[]`，最多 64 类）**：
   - 每类包含：`flags`（bit0 可见、bit1 高亮、bit2 孤立模式选中、bit3 剖切豁免）、`tintColor: vec4<f32>`、`offset: vec4<f32>`（支持对单个语义物体实时微调位移/抬起）；
   - [建议默认] 环境代理网格按 `semanticId` 拆分为独立 `ProxyGroup`（而非单一静态大网格），每个 `ProxyGroup` 绑定对应的激活状态与 `offset` 变换，同时服务于物理碰撞体、Pass 1B 现实阴影、Pass 2 代理网格遮挡与 Pass 6 线框可视化。当任一类别的 `visible` 或 `offset` 变化时，物理系统立即唤醒与该代理包围盒邻接的休眠刚体。
3. **空间剖切参数（`SliceUniform`，仅作用于现实 3DGS 管线）**：
   - `mode`（`0: 关闭`、`1: 平面剖切`、`2: 包围盒剖切`）、`planeOrigin`、`planeNormal`、`boxMin`、`boxMax`、`edgeWidth`、`edgeColor`、`targetSemanticMask`。
4. **预处理输出与排序缓冲**：
   - `projectedSplatsBuffer`：每个可见高斯输出 `centerNdc (vec2)`、`conic (vec3)`、`radiusPx (f32)`、`color (vec4)`、`viewDepth (f32)`、`ndcDepth (f32)`、`semanticId (u32)`、`sliceEdge (f32)`；
   - `sortKeysA / sortKeysB`（`u32`，低 16 位存量化深度键，保证从远到近排序）与 `sortValsA / sortValsB`（`u32`，存原始可见索引）；
   - `indirectDrawBuffer`：`DrawIndirectArgs`（`vertexCount = 6`、`instanceCount = visibleCount`、`firstVertex = 0`、`firstInstance = 0`），避免 CPU 读回可见数量。

### 5.2 每帧 WebGPU 多 Pass 渲染管线

```mermaid
flowchart TB
    P0["Pass 0 (按需触发): Light Probe 6面 Cubemap 渲染 -> WGSL Compute L2 SH + 主光源归约"]
    P1A["Pass 1A: Virtual Shadow Map (depth32float, 1024x1024)"]
    P1B["Pass 1B: Real Proxy Occluder Shadow Map (depth32float, 512x512, 按语义动态同步)"]
    P2["Pass 2: Virtual PBR 几何渲染 -> virtualColorTex + virtualDepthTex (+ 可选 EnvMesh 深度预通)"]
    P3["Pass 3: 3DGS Compute 预处理 (语义/剖切/剔除/投影) + 2-Pass 8-bit GPU Radix Sort"]
    P4A["Pass 4A: 3DGS 混合光栅化 (MRT: hybridColor + splatDepthAccum + overdraw)"]
    P4B["Pass 4B: 3DGS 核心深度与语义 ID 通道 (alpha>0.3 硬深度 -> splatCoreDepth + semanticIdTex)"]
    P5["Pass 5: 全屏合成 + 3DGS 深度重建 Shadow Catcher + 7种调试视图切换 + ACES 色调映射"]
    P6["Pass 6: 3D 研发 Gizmos 叠加 (代理网格线框 / 碰撞法线 / SH光球与主光射线 / 剖切框)"]

    P0 -. "更新 LightingUniform" .-> P1A
    P0 -. "更新 LightingUniform" .-> P1B
    P0 -. "更新 LightingUniform" .-> P2
    P0 -. "更新 LightingUniform" .-> P5
    P1A --> P2
    P1B --> P2
    P1A --> P5
    P2 --> P4A
    P3 --> P4A
    P3 --> P4B
    P4A --> P5
    P4B --> P5
    P2 --> P5
    P5 --> P6
```

#### 关键 Pass 数学与工程细节

1. **Pass 0：基于 3DGS 的在线光照估计（JD #3）**
   - 触发时机：场景加载完成时、用户拖动 3D 光照探针位置时、语义物体显隐发生显著变化后点击“重新估计”时。
   - 使用同一套 3DGS 渲染管线（禁用虚拟物体与剖切线），以 90° FOV 朝 ±X/±Y/±Z 渲染 `64×64×6` 的 `rgba16float` Cubemap。
   - WGSL Compute Shader 以立体角权重 $d\omega = \frac{4}{(1 + u^2 + v^2)^{3/2} \cdot 64^2}$ 遍历所有像素，做并行归约输出：
     - **L2 球谐 9 阶 RGB 漫反射辐照度系数**（已乘入 Lambertian 卷积系数 $A_0 = \pi, A_1 = \frac{2\pi}{3}, A_2 = \frac{\pi}{4}$）；
     - **主光源估计**：定位高亮区域的方向加权质心作为 `keyLightDir`，统计高亮集群总辐射度与总环境辐射度之比得到 `keyLightColor` 与 `shadowStrength`；
     - 同时把 `64×64×6` Cubemap 生成简单的 mip 链（或解析近似预滤波）供金属 PBR 物体镜面反射使用。
   - **对照实验开关**：面板提供 `光照估计: 开 / 关`（关时回退为固定中性白光 + 无环境 IBL），直观呈现光照估计的价值。

2. **Pass 2 + Pass 4A + Pass 4B：双向虚实深度遮挡与精确语义拾取（JD #1 + #4 + #5）**
   - **三种遮挡模式切换**：
     - **`3DGS 精确深度遮挡（默认）`**：Pass 2 将虚拟 PBR 物体写入 `virtualColorTex` 与 `virtualDepthTex`。Pass 4A 将 `hybridColorTex` 初始化为 `virtualColorTex`，绑定 `virtualDepthTex` 为只读深度附件（`depthCompare: 'less'`, `depthWrite: false`），从后向前光栅化 3DGS。位于虚拟体**后方**的高斯被硬件深度测试直接剔除（虚拟体遮挡现实）；位于虚拟体**前方**的高斯通过深度测试并以平滑高斯 Alpha 混合覆盖在虚拟体之上（现实前景精准遮挡虚拟体，保留杯柄/绿植叶片柔和边缘）。
     - **`环境代理网格遮挡（JD #1 经典 MR 对照模式）`**：在 Pass 2 渲染虚拟 PBR 物体前，先将环境代理网格做一次 Depth-Only Pre-Pass 写入 `virtualDepthTex`，让虚拟体仅受代理网格深度遮挡，直观展示“粗网格遮挡”与“逐高斯精确遮挡”的画质差异。
     - **`关闭遮挡（对照模式）`**：3DGS 与虚拟体不做相互深度剔除，虚拟体始终浮在最前，用于一眼对比遮挡的重要性。
   - **Pass 4A 的 MRT 附加输出**：
     - 附件 0 (`hybridColorTex`, `rgba16float`)：标准从后向前混合的虚实融合颜色；
     - 附件 1 (`splatDepthAccumTex`, `rg32float` 或 `rgba16float`)：同样在 `depthCompare: 'less'` 下按相同 Alpha 混合公式累积 `(viewDepth, ndcDepth, sliceEdge, alpha)`，供后续计算可见 3DGS 像素的期望深度 `expectedNdcDepth = accum.g / max(accum.a, 1e-4)`；
     - 附件 2 (`overdrawTex`, `r16float`, additive `one, one`)：每通过一次有效高斯片元（`alpha > 1/255`）累加 `1.0`，供 Overdraw 热力图调试。
   - **Pass 4B（核心硬深度与无混叠语义 ID）**：
     - 整数 `semanticId` 不可做 Alpha 线性混合。Pass 4B 复用已投影缓冲，仅保留高不透明度高斯核（例如 `alpha > 0.30`），开启 `depthWrite: true, depthCompare: 'less'` 写入 `splatCoreDepthTex (depth32float)` 与 `semanticIdTex (r32uint)`。
     - 这样既得到像素级精准、零串色的语义分割图（`Semantic Mask` 视图 & 鼠标点击/悬停 O(1) 拾取），也为 `Occlusion X-Ray` 视图提供了干净的现实表面深度参照。

3. **Pass 3：GPU 2-Pass 8-bit Radix Sort**
   - 预处理 Compute Shader 将视锥内、未被隐藏、未被剖切的高斯映射为 16-bit 反向深度键（远大近小或按 back-to-front 约定单调映射 `0..65535`，支持对数分布以提高近处深度分辨率）。
   - 执行两轮 8-bit Radix Sort（先排低 8 位，再排高 8 位）：每轮包含 `Histogram (256 bins per workgroup)` → `Exclusive Prefix Sum` → `Stable Scatter`。
   - 排序全部留在 GPU 端，配合 `indirectDrawBuffer` 直接驱动 Pass 4A/4B 绘制，无 CPU 同步停顿。

4. **Pass 1A / Pass 1B + Pass 5：双向虚实阴影与调试视图合成**
   - **Pass 1A（`Virtual Shadow Map`, `1024×1024`）**：仅渲染所有虚拟 PBR 物体，既输入 Pass 2 做虚拟体自阴影，也输入 Pass 5 做现实 3DGS 表面投影；
   - **Pass 1B（`Real Proxy Occluder Shadow Map`, `512×512`）[建议默认]**：从同一主光源方向仅渲染当前处于激活状态的按语义代理子网格（应用各自 `offset`），**仅输入 Pass 2 供虚拟 PBR 物体采样**，由此实现“虚拟球滚进木质支架下方或陶瓷杯背后自然变暗”，同时彻底避免对已经自带烘焙/真实光照的 3DGS 画面造成双重阴影；
   - **Pass 5（3DGS Shadow Catcher + 调试合成）**：对于每个可见的现实 3DGS 像素（虚拟体未覆盖或前景高斯覆盖率高），利用 `expectedNdcDepth` 与 `invViewProj` 反算世界坐标 $P_{\text{world}}$，投影到 Pass 1A 的 `Virtual Shadow Map`（带可调斜率/法线偏移防止阴影痤疮），执行 3×3 PCF 软阴影采样；阴影衰减根据 Pass 0 估计出的 **L2 SH 环境光比例** 调制阴影底色（如暖台灯下投出带环境冷调的自然软影）；最后根据 `DebugViewMode` 统一输出 7 种视图之一，并对主视觉画面做 ACES Filmic 色调映射与 sRGB 输出。

---

## 6. 场景资产、物理交互与用户体验闭环

### 6.1 双轨场景闭环

1. **内置秒开精调场景：`Studio Desk（暖灯书桌）`**
   - [建议默认] 在启动时通过确定性场景生成器（或打包的紧凑二进制 `.splat` + `.meta.json`）在 `< 1.5s` 内构建约 **100K–120K 各向异性贴面 3D 高斯**，呈现一个构图考究的书桌角落：
     - `ID 0 — 木质桌面与墙角背景`（平坦碰撞支撑面 + 细微木纹色调变化）
     - `ID 1 — 陶瓷马克杯`（带镂空杯柄，极佳的复杂轮廓遮挡测试物）
     - `ID 2 — 暖光护眼台灯`（位于左上方，为场景提供清晰可见的主光源方向，用户一眼验证主光源估计是否准确）
     - `ID 3 — 精装书堆`（阶梯高度平面，球体可从书堆滚落到桌面）
     - `ID 4 — 桌面绿植盆栽`（叶片细碎，专门展示 3DGS 柔和边缘遮挡 vs 粗网格遮挡的碾压差距）
     - `ID 5 — 木质桌面支架/摆件`（下方留有穿行桥洞，虚拟小球可直接滚穿其下方并被实时遮挡！）
   - 烘焙柔和的台灯方向明暗与接触 AO 到高斯颜色/SH 系数中，配套精确的 **环境代理碰撞网格（Proxy Mesh）**。
2. **外部真实 `.ply` / `.splat` 拖入支持（完整闭环，上限 30 万高斯 + 自动抽稀）**
   - 直接拖入任意标准 INRIA `.ply`（支持二进制 little-endian，SH 0–3 阶）或 `.splat` 文件；超过 300,000 点时按不透明度与体积贡献自动抽稀至 30 万以内并提示用户；
   - **[建议默认] 全新轻量 `.meta.json` 伴随协议**（无历史格式包袱，全部字段可选）：
     - `worldTransform`：坐标系朝向对齐（旋转/缩放/平移，用于纠正不同采集工具的 Y-down / Z-up 差异）；
     - `defaultCamera` & `defaultLightProbe`：初始机位与探针位置；
     - `semantics`：语义类别字典 `[{ id, name, color }]`；
     - `proxyColliders`：按 `semanticId` 归属的基础几何体碰撞代理列表（`planes` + `boxes`，不引入臃肿三角网 JSON，保证导入轻快且与窄相碰撞无缝衔接）。
   - 无伴随 `.meta.json` 时的 **全自动统一管线（语义与碰撞 1:1 统一）**[建议默认]：
     1. 自动归一化尺度与相机初始朝向，确保模型居中可见；
     2. 自动执行 **RANSAC 主平面检测** 提取地面/桌面碰撞平面（归入 `ID 0: Ground/Surface`）；
     3. **统一语义与碰撞聚簇**：若 `.ply` 含自定义 `semantic_id` 属性，则直接按每个类别的密实点云包络拟合 OBB/AABB 碰撞代理；若无 `semantic_id`，则对主平面上方的高不透明度高斯点执行一次统一的空间体素连通/K-Means 聚簇（最多 8–12 组），**同步产出每个聚簇的 `semanticId` 与对应的 1:1 碰撞/遮挡代理盒**，彻底杜绝语义隐藏与物理碰撞脱节；
     4. 自动运行 Pass 0 在线提取该真实场景的 L2 SH 环境光与主光源方向，并支持用户自由拖放剖切面/剖切盒。

### 6.2 交互操作、虚拟投放物与物理引擎

- **相机控制**：平滑阻尼 Orbit / Pan / Zoom（鼠标拖拽旋转、右键/Shift+拖拽平移、滚轮缩放、`R` 重置视角），并支持 `WASD` 自由漫游切换。
- **4 种虚拟 PBR 投放物**（点击桌面或任意表面射线拾取位置，从上方轻落或朝点击方向轻抛）：
  1. `铬金属球`（Metallic 1.0, Roughness 0.08 — 镜面直显 3DGS 环境反射）
  2. `哑光陶瓷圆环结`（Metallic 0.0, Roughness 0.72 — 直显 SH 漫反射与柔和接触阴影）
  3. `拉丝铜立方体`（Metallic 0.85, Roughness 0.35 — 棱角弹跳与旋转惯性极直观）
  4. `析光小机甲 / Prism Bot`（多部件程序化 PBR 几何组合体 — 增加主页把玩趣味性）
- **轻量刚体物理（纯 TypeScript，120 Hz 固定步长）**：
  - 球/包围盒与环境代理网格（平面 + OBB/三角形）及虚拟体之间的弹性碰撞、滑动摩擦、角速度翻滚与静止休眠，确保物体稳稳停在桌面或书堆上不抖动、不穿模；
  - 碰撞瞬间记录最近接触点与法线，在 `Env Collision Mesh` 调试视图中实时高亮绘制。
- **3 个一键演示剧本（Demo Presets，顶部快捷胶囊）**：
  1. **「虚实遮挡与弹跳」**：重置视角，连续投放金属球与铜块，使其滚过桌面支架下方、躲到陶瓷杯与绿植背后，并可一键切 `Occlusion X-Ray` 看被遮挡轮廓。
  2. **「借光投影与探针」**：摆放一组不同粗糙度的 PBR 物体，开启场景内 3D **L2 SH 光球 + 主光射线**，引导拖动探针或一键开关光照估计做 A/B 对比。
  3. **「语义点消与剖切」**：高亮并一键隐藏真实陶瓷杯（原地落下虚拟替代物体），同时开启带全息发光边线的空间剖切面缓慢扫过书桌。

### 6.3 7 种算法可视化调试视图

1. `MR Final`：完整虚实融合渲染（默认）
2. `3DGS Depth`：逐像素 3DGS 深度图（Turbo 伪彩色，带近/远裁剪滑块）
3. `Occlusion X-Ray`：将“被现实 3DGS 遮挡的虚拟物体像素”高亮为青色 X 光透视轮廓，直观验证虚实深度排序
4. `Env Collision Mesh`：半透明青绿环境代理网格线框 + 实时物理碰撞接触点与法线箭头
5. `Semantic Mask`：基于 Pass 4B 语义 ID 缓冲的清晰色块视图 + 鼠标悬停显示类别名与高斯数
6. `Lighting Probe`：场景内实时显示 3D L2 SH 辐照度光球 + 主光源方向箭头 + 角落 6 面 Cubemap 展开条
7. `Overdraw Heatmap`：逐像素重叠高斯数量热力图（蓝→绿→黄→红），配合性能条直观定位光栅化热点

### 6.4 性能监控面板（HUD 左下角可折叠）

- FPS / 帧耗时（ms）
- 高斯总量 / 视锥与剖切后可见高斯数
- GPU 分阶段耗时（支持 `timestamp-query` 时显示精确 GPU 毫秒数，否则明确标注 CPU 近似耗时）：
  - `Preprocess` / `Radix Sort` / `Virtual & Shadow` / `Splat Raster` / `Composite`

---

## 7. 留给实施规划与开发者的自由度（What's Left to the Builder）

以下工程实现细节交由后续规划与实施阶段自主拍板，无需反复确认：

- 源码目录划分、Vite 配置、TypeScript 严格模式配置与单元测试框架选型（如 Vitest 测试数学库、SH 投影精度、PLY 解析器与碰撞求解器）；
- 2-Pass 8-bit Radix Sort 的具体 workgroup 大小、prefix-sum 分层实现细节（如 BLELLOCH / multi-level scan）及边界填充策略；
- 剖切面交互 Gizmo 与光照探针拖拽手柄的具体视觉造型与鼠标拾取判定半径；
- 左侧/右侧 HUD 的具体配色微调、动画缓动曲线、移动端窄屏提示与中英双语切换细节；
- 内置 `Studio Desk` 高斯程序化生成器的具体采样密度分配策略（只要满足视觉丰满连贯、加载 ≤ 2s、帧率 ≥ 60 FPS 与各语义部件轮廓清晰即可）。

# ◆ 析光 · SplatPrism

> **Split the splat. Blend the real.**  
> 纯手写 **Native WebGPU + WGSL** 混合现实（MR）× 3D Gaussian Splatting（3DGS）虚实融合沙盒与算法可视化研发工作台（零 3D 引擎依赖，生产包仅 ~48 KB gzip）。

<p align="center">
  <img src="./docs/screenshots/preset1-mr-occlusion.png" width="49%" alt="Preset 1: MR Depth Occlusion & Physics" />
  <img src="./docs/screenshots/preset2-lighting-probe.png" width="49%" alt="Preset 2: Online 64x64x6 Cubemap to L2 SH & Key Light Probe" />
</p>
<p align="center">
  <img src="./docs/screenshots/preset3-semantic-slice.png" width="49%" alt="Preset 3: Semantic Object Hide & Holographic Spatial Slicing" />
  <img src="./docs/screenshots/debug-occlusion-xray.png" width="49%" alt="Debug View: Occlusion X-Ray Diagnostics" />
</p>

---

## 核心特性（MR 空间感知渲染闭环）

| 模块 | 实现机制 | 亮点与交互体验 |
| :--- | :--- | :--- |
| **纯 WebGPU 3DGS 渲染器** | WGSL Compute 预处理（视锥剔除、EWA 3D→2D 协方差、特征值定向椭圆 Quad、SH 0–3 阶求值）+ **纯 WGSL 2-Pass 8-bit GPU Radix Sort**（65,536 对数深度层级，零每帧 CPU 回读） | Apple Silicon 实测 **60 FPS**：Preprocess ~0.18 ms、Radix Sort ~0.44 ms、Splat Raster ~8 ms |
| **双向虚实遮挡与物理碰撞** | Pass 2 虚拟 PBR 深度缓冲 + Pass 4A 逐高斯深度混合测试 + Pass 2A 独立环境代理网格深度预通 + 120 Hz 纯 TS 刚体碰撞求解器 | 一键 A/B/C 对照 **3DGS 精确深度遮挡 / 环境代理网格遮挡 / 关闭遮挡**；虚拟球在书堆与桌面弹跳、滚穿木桥洞、被马克杯弯曲边缘柔和遮挡 |
| **在线 SH 环境光、主光源估计与双向阴影** | Pass 0 从可移动 3D 探针实时渲染 `64×64×6` 浮点 Cubemap → WGSL Compute 立体角加权归约输出 **L2 球谐 9 阶辐照度系数 + 主光源方向/颜色/阴影强度** | 金属铬球实时反射 3DGS 真实场景；Pass 1A + Pass 5 实现**虚拟→现实 3DGS 深度重建 Shadow Catcher**，Pass 1B 实现**现实代理网格→虚拟 PBR 双向阴影**（滚进桥下自然变暗且绝不双重压暗 3DGS） |
| **语义编辑与全息空间剖切** | 64 类动态语义状态缓冲 + Pass 4B 硬深度 `r32uint` 语义 ID 缓冲（支持 O(1) GPU 像素精确拾取）+ 平面/包围盒空间剖切 | **语义编辑与物理/遮挡/阴影 1:1 实时联动**：隐藏陶瓷杯或抬起书堆时，碰撞体同步禁用/移动并立即唤醒上方静止刚体；剖切仅作用于现实 3DGS 层，保留虚拟体与物理支撑完整 |
| **7 种算法可视化研发视图** | 全屏合成着色器 + Pass 6 3D 研发 Gizmos + WebGPU `timestamp-query` 分阶段耗时监控 | `MR 融合` / `3DGS 深度 (Turbo)` / `遮挡 X-Ray` / `碰撞网格与接触法线` / `语义掩码` / `光照探针 (L2 SH 光球 + 主光射线 + 6面 Cubemap 条)` / `过绘热力图` |
| **秒开内置场景 + 外部 `.ply`/`.splat` 零配置导入** | 内置确定性 110K 贴面各向异性 `Studio Desk`（6 个语义物体 + 1:1 代理网格）；拖入外部二进制 `.ply` / 32-byte `.splat` 与可选 `.meta.json` | 超过 **30 万高斯**自动按视觉贡献度（`opacity × scale_volume`）抽稀并提示；无元数据扫描自动执行 **RANSAC 主平面检测 + 统一 1:1 语义/碰撞聚簇 + 在线光照重估计** |

---

## WebGPU 7-Pass 渲染管线架构

```mermaid
flowchart TB
    P0["Pass 0 (按需): 64×64×6 Cubemap 捕获 -> WGSL Compute L2 SH + 主光源归约"]
    P1A["Pass 1A: Virtual Shadow Map (1024×1024 depth32float)"]
    P1B["Pass 1B: Real Proxy Occluder Shadow Map (512×512, 按语义动态同步)"]
    P2A["Pass 2A (可选): Proxy Depth Pre-Pass (环境网格遮挡对照模式)"]
    P2B["Pass 2B: Virtual Cook-Torrance GGX PBR (L2 SH + Cubemap IBL + 双向阴影)"]
    P3["Pass 3: 3DGS Compute 预处理 (7个 Storage Buffer <= 默认上限8) + 2-Pass 8-bit GPU Radix Sort"]
    P4A["Pass 4A: 3DGS MRT 混合光栅化 (splatColor + linear viewZ depthAccum + overdraw)"]
    P4B["Pass 4B: 3DGS 核心硬深度 + r32uint 语义 ID (用于语义掩码 / X-Ray / GPU 像素拾取)"]
    P5["Pass 5: 全屏合成 + 深度重建 3DGS Shadow Catcher + 7种调试视图 + ACES 色调映射"]
    P6["Pass 6: 3D 研发 Gizmos (碰撞网格线框 / 接触法线 / L2 SH 球谐光球 / 主光射线 / 剖切框)"]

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

---

## 快速开始

### 环境要求
- Node.js `>= 20`（实测 `v22.22.0`）
- 支持 WebGPU 的现代桌面浏览器（Chrome / Edge 113+ 或开启 WebGPU 的 Safari 26+）

### 本地开发与测试

```bash
npm install
npm run dev       # 启动本地开发服务器 (http://localhost:5173)
npm test          # 运行 32 项单元测试 (Vitest)
npm run build     # 严格 TypeScript 校验 + 生产静态包构建 (dist/)
```

### 交互操作指南

- **一键演示剧本**：顶部胶囊或快捷键 `1`（虚实遮挡与弹跳）、`2`（借光投影与探针）、`3`（语义点消与剖切）
- **相机漫游**：左键拖拽旋转、`Shift + 拖拽` 或右键拖拽平移、滚轮缩放、`WASD / QE` 移动、`R` 重置视角
- **场景交互**：
  - `投放物体` 模式：左键点击桌面/书堆任意位置投放虚拟 PBR 物体（快捷键 `Space` 随机投放）
  - `语义拾取` 模式：左键点击现实物体进行 O(1) GPU 精确拾取，在右侧面板隐藏、孤立、豁免剖切或调节 Y 轴抬升
  - `移动探针` 模式：左键点击任意表面迁移光照探针并实时重算 6 面 Cubemap → L2 SH 与主光源
- **导入外部扫描**：将标准 INRIA 二进制 `.ply` 或 32-byte `.splat` 文件（可连同伴随 `.meta.json`）直接拖入浏览器窗口即可。

---

## 目录结构

```text
src/
├── math/                  # 右手系 Y-up WebGPU [0,1] 矩阵、四元数与 L2 球谐参考数学
├── camera/                # 阻尼 Orbit / Pan / Zoom / WASD 相机
├── scene/                 # Studio Desk 110K 高斯生成器、PLY/Splat 300K 抽稀解析、RANSAC+1:1 自动分组
├── physics/               # 4 种程序化 PBR 几何体 + 120 Hz 语义联动刚体碰撞引擎
├── gpu/
│   ├── context.ts         # WebGPU 设备初始化、timestamp-query 封装与错误捕获
│   ├── buffers.ts         # 16 字节对齐 Uniform/Storage 打包器与对数深度键量化
│   ├── radixSort.ts       # 纯 WGSL 2-Pass 8-bit 稳定 GPU 基数排序
│   ├── lightProbe.ts      # Pass 0 64×64×6 浮点 Cubemap 捕获与 SH/主光归约
│   ├── renderer.ts        # 7-Pass 混合现实 WebGPU 渲染管线与 GPU 像素拾取
│   └── shaders/           # 7 个纯手写 WGSL 着色器
└── app/                   # 一键演示剧本、应用控制器与可折叠深色玻璃态 HUD
docs/superpowers/          # 完整设计文档与实施计划归档
tests/                     # 7 组单元测试（数学/SH、场景生成、PLY/抽稀、自动分组、物理联动、GPU缓冲对齐、剧本）
```

## 开源协议

MIT

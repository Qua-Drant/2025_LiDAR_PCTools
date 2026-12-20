# 激光雷达点云处理与单木分割系统（2025_LiDAR_PCTools）

[![Windows CI](https://github.com/Qua-Drant/2025_LiDAR_PCTools/actions/workflows/build.yml/badge.svg)](https://github.com/Qua-Drant/2025_LiDAR_PCTools/actions/workflows/build.yml)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)

基于 **PCL（Point Cloud Library）**、**Eigen**、**OpenCV** 与 **LASlib** 构建的 Windows x64 激光雷达点云处理工具集，面向林业激光雷达数据处理与单木参数提取，提供格式转换、渐进形态学地面滤波、统计去噪、法向量与协方差特征解算、平面/区域生长分割、粗精配准、单木分割（CHM + 杆状物树干提取 + 三点稳健胸径拟合）以及点级/对象级精度评估共 **8 个独立命令行与交互双模工具**。

> **免编译开箱即用（推荐普通用户）**  
> 直接前往 [**GitHub Releases**](https://github.com/Qua-Drant/2025_LiDAR_PCTools/releases) 下载最新 `2025_LiDAR_PCTools-v1.0.0-win-x64.zip`。压缩包内已打包全部 **8 个 Release x64 可执行程序（`.exe`）** 与 **140 个运行库（`.dll`）**，在 Windows 10/11 x64 上解压后无需安装 Visual Studio 或配置 PCL 环境即可直接运行。  
> *(注：`main` 分支不再跟踪 `bin/*.exe`，仅保留开发编译与 CI 所需的 `bin/*.dll` 运行库；本地 `MSBuild` 编译生成的 `.exe` 会自动输出到 `bin/` 目录。)*

---

## 实测效果预览

![单木分割实测结果](docs/img/single_tree_segmentation.png)

![核心点云处理模块实测效果与修复前后对比](docs/img/before_after_comparison.png)

---

## 功能模块一览

全部 8 个模块统一采用**命令行参数优先 + 无参数交互回退**设计，默认启用控制台 UTF-8 输出，支持含空格或引号的文件路径，成功退出码为 `0`、异常退出码非 `0`，可通过 `--view` 开启 PCL 三维可视化窗口、`--help` 查看用法。

| # | 模块（可执行文件） | 源码位置 | 核心算法与功能 |
|---|---|---|---|
| 1 | `IOandVisualization` | `src/IOandVisualization/` | `las2pcd`（LAS/LAZ 转带强度二进制 PCD）、`pcd2txt`（PCD 转 RGB 或强度 TXT）及伪彩色点云可视化 |
| 2 | `GroundMorphFilter` | `src/GroundMorphFilter/` | 渐进形态学地面滤波（最低点栅格化 + 快照填洞 + 多尺度开运算 + 坡度自适应高差阈值分离地面/非地面点） |
| 3 | `NoiseFilter` | `src/NoiseFilter/` | 统计离群点滤波（支持 KdTree / Octree 空间索引、KNN / 半径搜索与浮点标准差倍数阈值） |
| 4 | `NormalCalculation` | `src/NormalCalculation/`、`inc/NormalCal.h` | 点云法向量与曲率解算（支持 PCA 协方差特征分解与局部中心化自适应最小二乘拟合，支持 `.pcd` / `.txt` 与几何特征落盘） |
| 5 | `Segmentation` | `src/Segmentation/` | 点云分割：RANSAC 多平面迭代分割（`rp`）与法向/曲率区域生长分割（`rg`） |
| 6 | `PCRegistration` | `src/PCRegistration/` | 点云配准：PFH 特征匹配 + RANSAC 粗配准（`C`）与中值截断 ICP 精配准（`F`） |
| 7 | `SingleTreeSegmentation` | `src/SingleTreeSegmentation/` | 林业单木分割：分层欧氏聚类 + 垂直条件欧氏聚类（CEC）提取树干、CHM 冠层分割、树高与三点圆拟合稳健胸径（DBH）估算 |
| 8 | `TreeDetectionEvaluation` | `src/TreeDetectionEvaluation/` | 单木提取精度评定：支持点级（Point-based）与对象级（Object-based）TP/FP/FN 统计及 Precision / Recall / F-score 计算 |

---

## 命令行与交互使用说明

进入解压后的 Release 目录（或源码编译后的 `bin/` 目录）运行对应程序；**不带任何参数直接运行 `.exe` 时将自动进入中文/英文交互提示模式**。

### 1. 点云格式转换与可视化（`IOandVisualization`）
```powershell
# 子命令 1：LAS/LAZ 转带强度的 PCD
.\IOandVisualization.exe las2pcd input.las output.pcd [--view]

# 子命令 2：PCD 转 TXT（支持 intensity 或 rgb）
.\IOandVisualization.exe pcd2txt output.pcd output.txt intensity [--view]

# 一步串联转换：LAS -> PCD -> TXT
.\IOandVisualization.exe input.las output.pcd output.txt intensity [--view]
```

### 2. 渐进形态学地面滤波（`GroundMorphFilter`）
```powershell
# 默认参数（resolution=2.0, windowMax=15, slopeTol=0.3, elevationTh=0.5, scalingFactor=1.05）
.\GroundMorphFilter.exe input.pcd ground.pcd nonground.pcd [--view]

# 自定义形态学参数
.\GroundMorphFilter.exe input.pcd ground.pcd nonground.pcd 2.0 15 0.3 0.5 1.05
```

### 3. 统计离群点去噪（`NoiseFilter`）
```powershell
# 默认 KdTree + KNN 搜索（K=10，标准差倍数=1.5）
.\NoiseFilter.exe noisy.pcd denoised.pcd 10 1.5 [--view]

# Octree 索引 + 半径搜索
.\NoiseFilter.exe noisy.pcd denoised.pcd 10 1.5 --index octree --search radius --radius 1.0
```

### 4. 法向量与协方差几何特征计算（`NormalCalculation`）
```powershell
# PCA 法向量计算（输出格式根据后缀自动选 PointNormal ASCII PCD 或 TXT）
.\NormalCalculation.exe input.pcd 15 normals.pcd --method pca [--features features.txt] [--view]

# 局部中心化最小二乘平面拟合法向量
.\NormalCalculation.exe input.pcd 15 normals.txt --method ls
```

### 5. 平面与区域生长分割（`Segmentation`）
```powershell
# RANSAC 多平面分割（rp）或区域生长分割（rg），输出带簇标签的 PointXYZL PCD
.\Segmentation.exe planes.pcd rp segmented_rp.pcd [--view]
.\Segmentation.exe scene.pcd rg segmented_rg.pcd [--view]
```

### 6. 点云粗配准与 ICP 精配准（`PCRegistration`）
```powershell
# C = PFH + RANSAC 粗配准；F = ICP 精配准
.\PCRegistration.exe source.pcd target.pcd F aligned.pcd [--view]
```

### 7. 林业单木分割与参数提取（`SingleTreeSegmentation`）
```powershell
# 输入 TXT 每行为：x y z intensity label（label != 0 的点参与处理）
.\SingleTreeSegmentation.exe forest_xyzil.txt .\out_trees
# 输出文件：
#   - out_trees/tree_parameters.txt   （单木 ID、X、Y、胸径 DBH、树高 Height）
#   - out_trees/trees_divpro_test.pcd （带单木归属标签的分割点云）
#   - out_trees/trees_divpro_test.jpg （自动放大至 >=400px 的 CHM 冠层分割预览图）
```

### 8. 树木检测精度评估（`TreeDetectionEvaluation`）
```powershell
# 输入 TXT 每行为：x y z label（label > 0 表示树木点）；--mode 支持 both / point / object
.\TreeDetectionEvaluation.exe result.txt gt.txt .\eval_out --mode both
# 输出点级与对象级 TP / FP / FN 点云（*.pcd）并在终端打印 Precision / Recall / F-score
```

---

## 从源码编译与自动化回归测试

### 开发环境与随仓依赖
- **操作系统**：Windows 10 / 11 x64
- **编译器**：Visual Studio 2022 或更新版本（安装「使用 C++ 的桌面开发」，平台工具集 `v143`，仅支持 **x64** 平台）
- **零外部安装依赖**：编译与运行所需的第三方头文件、x64 导入库及运行库已随仓附带：
  - `inc/`：PCL 1.11.1、Boost 1.69.0、Eigen 3.3.7、VTK 8.2.0、OpenCV 3.4.13、FLANN 1.9.1、LZ4 1.10.0、LASlib / LASzip
  - `lib/`：x64 Release 与 Debug 导入库/静态库
  - `bin/`：280 个运行库 `.dll`（140 个 Release DLL + 140 个 Debug DLL）
  - 属性表 `myproperty_release_x64.props`、`myproperty_debug_x64.props` 已预置包含目录、库目录、`/utf-8` 编译选项及输出目录（`bin/`）

### 编译步骤
用 Visual Studio 打开 `src/src.sln`，选择 **Release | x64**（或 **Debug | x64**）生成解决方案；或在 Developer PowerShell 中执行：
```powershell
MSBuild src/src.sln /m /p:Configuration=Release /p:Platform=x64
```
编译产出的 `.exe`（Release 为 `<模块>.exe`，Debug 为 `<模块>-gd.exe`）直接写入 `bin/`，与同目录 DLL 配套可直接运行。

### 端到端冒烟回归测试与 Release 打包
仓库内置纯 Python 标准库（零 `pip` 依赖）的合成点云生成器与端到端定量回归脚本：
```powershell
# 运行全部 8 个模块的 CLI、管道交互回退、异常退出码与定量精度断言（共 33 项检查）
pwsh -NoProfile -File tests/smoke.ps1

# 一键全新编译 Release x64、筛除全部 Debug 组件、生成免编译压缩包与 SHA256 并在仓外空白目录独立验包
pwsh -NoProfile -File tools/package_release.ps1 -Version v1.0.0 -OutputDir ..\releases
```

### 按需精简克隆
完整仓库含第三方库约 150 MB，可按需浅克隆或仅检出源码：
```powershell
# 浅克隆最新版本（不含历史记录）
git clone --depth 1 https://github.com/Qua-Drant/2025_LiDAR_PCTools.git

# 稀疏检出（本地已自备 PCL/VTK/OpenCV 环境，仅拉取源码）
git clone --depth 1 --filter=blob:none --sparse https://github.com/Qua-Drant/2025_LiDAR_PCTools.git
cd 2025_LiDAR_PCTools
git sparse-checkout set src inc/NormalCal.h myproperty_release_x64.props myproperty_debug_x64.props
```

---

## 合成基准数据集实测耗时与精度

以下数据在 Windows 11 x64（MSVC `v143` Release x64）下由 `tools/make_synthetic.py` 生成的确定性基准数据集实测得出，可通过 `pwsh -NoProfile -File tests/smoke.ps1` 一键复现：

| 模块与测试场景 | 输入规模 | 单次运行耗时 | 实测定量精度指标 |
|---|---:|---:|---|
| `IOandVisualization`（LAS 1.2 → PCD → TXT） | 12,400 点 | ~0.23 s | 点数 12,400 完整无损转换，含空格路径交互管道通过 |
| `GroundMorphFilter`（林分地面分离 / 阶梯矮台） | 12,400 点 / 1,681 点 | ~0.16 s | 地面 4,212 点（`max_z = 0.51 m`）；阶梯矮台 1,392 地面 / 289 非地面精确分离（`max_gz = 0.000 m`） |
| `NoiseFilter`（KdTree KNN，`K=10, mult=1.5`） | 12,460 点 | ~0.17 s | 60 个高空离群噪声点（`z = 18~28 m`）100% 剔除，保留 12,397 点 |
| `NormalCalculation`（过原点倾斜平面 PCA & LS） | 600 点 | ~0.11 s | PCA 与最小二乘法向与真值平均余弦相似度均为 `1.00000`（无 `NaN`） |
| `Segmentation`（RANSAC 双正交平面 + 15 噪点） | 1,615 点 | ~0.14 s | 精确提取 2 个平面簇（814 + 786 点），15 个稀疏噪点保持未聚类 |
| `PCRegistration`（ICP 5° 旋转 + 平移精配准） | 2,480 点 × 2 | ~0.23 s | 配准误差由初始 `0.852 m` 收敛至 `0.00001 m` |
| `SingleTreeSegmentation`（4 棵样木提取） | 12,400 点 | ~0.18 s | 4/4 样木检出，XY 位置误差 `< 0.01 m`，DBH `0.300 m`（真值 `0.30 m`），树高误差 `≤ 0.09 m` |
| `TreeDetectionEvaluation`（点级 + 对象级评估） | 12,400 点 | ~0.12 s | 点级与对象级（含次近邻质心匹配回归）Precision / Recall / F-score 均为 `100%` |

---

## 代码结构与许可证

```text
├── src/                         # 8 个 C++ 模块源码、共享 CLI 头 src/common/cli_utils.h 与 src.sln
├── inc/                         # NormalCal.h 及随附第三方头文件
├── lib/                         # x64 第三方导入库与静态库（Release / Debug）
├── bin/                         # 第三方运行库 DLL（编译生成的 exe 默认输出至此，已忽略不入库）
├── tools/                       # make_synthetic.py（合成点云生成）与 package_release.ps1（发版打包）
├── tests/                       # smoke.ps1（33 项端到端冒烟与定量回归测试）
├── docs/img/                    # 实测效果图
├── myproperty_*_x64.props       # Visual Studio x64 属性表
├── LICENSE                      # 本仓库自有代码许可证（MITNC-1.0 / MIT + NO CLAUDE License）
└── THIRD_PARTY_NOTICES.md       # 随附第三方组件及 LASlib LGPL-2.1 动态链接声明
```

- 本仓库自有代码采用源码可见（source-available）许可协议 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE) 授权（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）。
- 随仓及 Release 压缩包分发的第三方库（PCL、Boost、Eigen、VTK、OpenCV、FLANN、LZ4、LASlib/LASzip）各自遵循其开源许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

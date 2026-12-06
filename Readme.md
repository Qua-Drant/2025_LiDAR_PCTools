# 激光雷达点云处理与单木分割系统
## 项目概述
本项目是一个基于PCL（Point Cloud Library）的激光雷达点云处理系统，专注于森林LiDAR数据的处理和单木分割。项目包含多个功能模块，支持点云格式转换、可视化、分割算法和精度评估等功能。

## 功能模块
1. IOandVisualization - 点云IO与可视化模块
### 文件位置: src/IOandVisualization/IOandVisualization.cpp
### 主要功能:
- LAS格式点云转换为PCD格式（保留强度信息）
- PCD格式点云转换为TXT格式（支持RGB和强度两种模式）
- 点云可视化展示
- 支持强度值的伪彩色渲染
### 核心函数:
- las2pcd_XYZI(): LAS文件转PCD文件
- pcd2txt_RGB(): PCD文件转TXT文件（RGB模式）
- pcd2txt_intensity(): PCD文件转TXT文件（强度模式）
2. SingleTreeSegmentation - 单木分割模块
### 文件位置: src/SingleTreeSegmentation/SingleTimberDivision.cpp
### 主要功能:
- 基于欧氏聚类的树干检测
- 冠层高度模型（CHM）生成
- 杆状物提取和垂直聚类
- 单木参数计算（DBH胸径、树高等）
- 树冠分割和轮廓提取
### 关键算法:
- 杆状物提取: 使用水平分层+垂直条件欧氏聚类检测树干
- CHM生成: 基于栅格化的冠层高度模型
- 胸径计算: 基于三点拟合的稳健胸径估算
- 树冠分割: 基于树顶种子点的区域生长算法
### 参数配置:
```cpp
// 杆状物提取参数
const float POLE_Z_SLICE_HEIGHT = 5.2f;               // 垂直分析高度
const float POLE_Z_SLICE_RESOLUTION = 0.4f;           // 分层厚度
const float POLE_HORIZONTAL_CLUSTER_TOLERANCE = 0.3f; // 水平聚类容差
const float POLE_MAX_HORIZONTAL_DIAMETER_THRESHOLD = 0.8f; // 最大直径阈值

// 单木分割参数
const float MIN_TREETOP_NORMALIZED_HEIGHT = 0.5f;     // 最小树顶高度
const float CROWN_RADIUS_FACTOR = 0.65f;              // 树冠半径因子
```
3. TreeDetectionEvaluation - 树木检测精度评估模块
### 文件位置: src/TreeDetectionEvaluation/TreeDetectionEvaluation.cpp
### 主要功能:
- 基于点的精度评估
- 基于对象的精度评估
- TP/FP/FN统计分析
- 精度指标计算（Precision、Recall、F-score）
### 评估指标:
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F-score = 2 × Precision × Recall / (Precision + Recall)
4. Segmentation - 点云分割模块
### 文件位置: src/Segmentation/（Segmentation.cpp、RegionGrowing.cpp、RANSACPlane.cpp）
### 支持算法:
- 区域生长分割（RegionGrowing）
- RANSAC平面分割

5. GroundMorphFilter - 地面点滤波模块
### 文件位置: src/GroundMorphFilter/（GroundMorphFilter.cpp、morthFilter.cpp）
### 主要功能:
- 渐进形态学滤波：按栅格分辨率建立最低点格网，结合坡度自适应高程阈值，逐步增大形态学窗口，分离地面点与非地面点
- 输入一个 PCD，分别保存地面点 PCD 和非地面点 PCD，可选可视化
6. NoiseFilter - 噪声点滤波模块
### 文件位置: src/NoiseFilter/NoiseFilter.cpp
### 主要功能:
- 统计滤波：计算每个点到 K 个近邻的平均距离，距离超过「平均值 + 倍数 × 标准差」的点视为噪声
- 运行时输入 K 值和标准差倍数，保存去噪后的 PCD，可选可视化
7. NormalCalculation - 法向量计算模块
### 文件位置: src/NormalCalculation/NormalCalculation.cpp（头文件 inc/NormalCal.h）
### 主要功能:
- 对每个点的 K 近邻做协方差特征分解，求法向量和曲率（λ3 / (λ1+λ2+λ3)）
- 运行时输入 K 值，可选可视化
8. PCRegistration - 点云配准模块
### 文件位置: src/PCRegistration/PCRegistration.cpp
### 主要功能:
- 粗配准（输入 C）：特征匹配后用 RANSAC 排除误匹配，求解最优 R、T
- 精配准（输入 F）：ICP
- 输入待配准点云和参考点云（PCD），输出变换后的点云 PCD，可选可视化

## 依赖（已随仓库提供）
仓库自带编译和运行所需的头文件、库和 DLL，不需要另外安装 PCL 等依赖：
- `inc/`：头文件（PCL 1.11.1、Boost 1.69、Eigen 3.3.7、VTK 8.2、OpenCV 3.4.13、FLANN 1.9.1、LZ4 1.10.0、LASlib/LASzip 3.4.3）
- `lib/`：x64 静态/导入库（Release 与 Debug 两套，Debug 版文件名带 `d`、`-gd-` 或 `-debug`）
- `bin/`：运行所需 DLL，以及 8 个模块已编译好的 exe（Release 为 `<模块>.exe`，Debug 为 `<模块>-gd.exe`）
- 两个属性表 `myproperty_release_x64.props`、`myproperty_debug_x64.props` 已配置好包含目录、库目录和输出目录（`bin/`）
- 第三方库许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

### 开发环境
- Windows 10/11 x64
- Visual Studio 2022 或更新版本，带「使用 C++ 的桌面开发」（平台工具集 v143）

## 代码结构
```
├── src/
│   ├── src.sln                      # 解决方案，包含下面 8 个项目
│   ├── GroundMorphFilter/
│   ├── IOandVisualization/
│   ├── NoiseFilter/
│   ├── NormalCalculation/
│   ├── PCRegistration/
│   ├── Segmentation/
│   ├── SingleTreeSegmentation/      # 只编译 SingleTimberDivision.cpp
│   └── TreeDetectionEvaluation/
├── inc/                             # 第三方头文件
├── lib/                             # 第三方库
├── bin/                             # DLL 与已编译的 exe
└── myproperty_*_x64.props           # 属性表
```

## 编译步骤
1. 先补齐缺失的 Boost 头文件（见下方「已知问题」），否则编译会报 `C1083: 无法打开包括文件: “boost/preprocessor/debug/error.hpp”`。
2. 用 Visual Studio 打开 `src/src.sln`，平台选 **x64**，配置选 Release 或 Debug，「生成解决方案」。
   或在「Developer PowerShell for VS」中运行：
   ```
   MSBuild src/src.sln /m /p:Configuration=Release /p:Platform=x64
   ```
3. exe 输出到 `bin/`（Release 为 `<模块>.exe`，Debug 为 `<模块>-gd.exe`），DLL 已在同一目录，可直接运行。

2026-12-06 用 Visual Studio 18 Community（MSBuild，v143 / MSVC 14.44）实测：补齐头文件后 Release x64、Debug x64 两种配置 8 个项目全部编译通过；不补则 8 个项目全部失败。Win32 配置没有对应的库，不可用。

### 已知问题：仓库缺 22 个 Boost 1.69 头文件
`.gitignore` 里为 VS 生成目录写的 `[Dd]ebug/`、`Win32/`、`ARM/` 规则不限位置，提交时把 `inc/boost` 下同名目录里的头文件也忽略掉了，共 5 个目录、22 个文件：

- `boost/preprocessor/debug/`（assert.hpp、error.hpp、line.hpp）
- `boost/spirit/home/classic/debug/`（含 `impl/`，共 6 个文件）
- `boost/bimap/detail/debug/`（static_error.hpp）
- `boost/thread/win32/`（12 个文件）
- `boost/predef/hardware/simd/arm/`（versions.h）

补法：从 Boost 1.69.0 官方源码（<https://archives.boost.io/release/1.69.0/source/>，或 GitHub boostorg 各子库的 `boost-1.69.0` 标签）中把上面 5 个目录复制到 `inc/boost/` 对应位置。这些目录被 `.gitignore` 忽略，复制后不会出现在 `git status` 中。

## 只下载部分内容
完整克隆约 150 MB（大部分是 `bin/`、`lib/`、`inc/` 里的第三方库及其历史）。可以按需少下：

- 只要最新版本、不要历史：
  ```
  git clone --depth 1 https://github.com/Qua-Drant/2025_LiDAR_PCTools.git
  ```
- 只看源码（自己已装好 PCL 等依赖，不用仓库自带的库）：
  ```
  git clone --depth 1 --filter=blob:none --sparse https://github.com/Qua-Drant/2025_LiDAR_PCTools.git
  cd 2025_LiDAR_PCTools
  git sparse-checkout set src
  ```
  这时需要自行修改两个 `.props` 属性表里的包含目录和库目录。

## 使用说明
1. 点云格式转换
```
# 运行 bin/IOandVisualization.exe
# 按提示输入 LAS 文件路径和输出 PCD 文件路径（路径中不要有空格）
# 再输入输出 TXT 文件路径，选择转换类型 RGB(1) / Intensity(2)
# 可选可视化
```
2. 单木分割
```
# 运行 bin/SingleTreeSegmentation.exe
# 注意：输入路径目前写死在 SingleTimberDivision.cpp 的 main() 开头（path 和 infpath），需先改成自己的路径并重新编译；结果也保存在该目录
# 输入点云TXT文件路径（格式：x y z intensity label）
# 程序自动进行树干检测和冠层分割
# 输出结果包括：
#   - 带标签的PCD文件
#   - 单木参数TXT文件
#   - 分割预览图像
```
3. 树木检测精度评估
```
# 运行 bin/TreeDetectionEvaluation.exe
# 输入检测结果文件和真值文件（TXT，每行 x y z label，label > 0 表示树木点；两个文件点数和坐标需一致）
# 选择评估模式（基于点/基于对象）
# 查看精度报告和保存评估结果
```
4. 其他模块（GroundMorphFilter、NoiseFilter、NormalCalculation、PCRegistration、Segmentation）
```
# 运行 bin/<模块>.exe，按提示输入 PCD 文件路径（路径中不要有空格）和参数
```
### 输入数据格式
LAS文件
- 标准LAS格式激光雷达点云
- 支持强度信息和RGB信息
TXT文件格式
```
# 格式1: X Y Z Intensity Label
1.23 4.56 7.89 120 1
2.34 5.67 8.90 150 2

# 格式2: X Y Z R G B
1.23 4.56 7.89 255 128 64
```
### 输出结果
#### 单木分割结果
- trees_divpro_test.pcd: 带标签的分割点云
- tree_parameters.txt: 单木参数文件
```
ID X Y DBH Height
  1 10.5 20.3 0.35 15.2
  2 15.8 25.7 0.42 18.6
```
- trees_divpro_test.jpg: 分割预览图
#### 精度评估结果
- point_based_true_positive.pcd
- point_based_false_positive.pcd
- point_based_false_negative.pcd
- object_based_*.pcd: 对象级评估结果

## 算法特色
1.	分层树干检测: 结合水平聚类和垂直条件欧氏聚类的树干检测方法
2.	稳健胸径估算: 基于三点拟合的抗噪声胸径计算算法
3.	多尺度评估: 同时支持点级和对象级的精度评估

## 技术优势
- 处理大规模点云数据（支持百万级点云）
- 适应复杂林分结构
- 高精度的单木参数提取
- 完整的精度评估体系

## 性能特征
- 处理速度: 约1000万点/分钟（取决于硬件配置）
- 内存占用: 约1GB RAM（500万点云）
- 检测精度: F-score通常>85%（依据数据质量）

## 常见问题
- Q: 运行时提示缺少DLL
- A: 从 `bin/` 目录运行 exe（DLL 都在该目录）；Debug 版 exe 需要带 `d` 后缀的 DLL，同样在 `bin/`
- Q: 处理大文件时内存不足
- A: 使用 x64 版本（仓库只提供 x64 库），或对大文件进行分块处理

---

注意: 请根据实际数据特点调整算法参数以获得最佳处理效果。仓库不包含示例点云数据。


# REFACTOR_REPORT：2025_LiDAR_PCTools

日期：2026-12-06｜分支：`refactor/auto-cleanup`（基于 `main` 的 `0b105692`）｜只在本地，未推送

## 分类
归档展示（2025 春 LiDAR 课程作业，PCL 点云处理与单木分割，C++/Visual Studio，3 星）。

## 检查级别
L3：按已确认方案不改代码，本分支只有这份报告。
本次核对的事实（与方案的前提略有出入，供 Justin 参考）：
- 仓库自带的预编译库是 vc141（如 `bin/boost_filesystem-vc141-mt-x64-1_69.dll`），但 `src/*/*.vcxproj` 写的工具集是 v143（30 处）和 v142（2 处），不是 v141。
- 本机 VS 18 Community 装有 v143（MSVC 14.44）和 v145 工具集，理论上可能编译（v141–v143 二进制兼容），但本次未尝试构建，结论仍按 L3 处理。

## 本次自动执行（最多 5 项）
无。L3 仓库禁止改代码。

## 高风险仅建议
1. **没有 LICENSE**：仓库公开且有 3 星，但没有许可证，别人在法律上不能复用。另外仓库内置了 Boost、Eigen、PCL、VTK、OpenCV、LASlib 的头文件和二进制，这些第三方许可证也没有随附说明。是否补由 Justin 决定，本次不自动添加。
2. **`bin/`（约 429 MB）、`lib/`（约 234 MB）、`inc/`（约 219 MB）不能删**：`myproperty_release_x64.props:10,20` 用相对路径 `..\..\inc`、`..\..\lib` 依赖它们，删了用户就不能开箱编译运行；不改写历史的话删了也不会让克隆变小。
3. **写死的本机路径**：`src/SingleTreeSegmentation/SingleTimberDivision.cpp:532`、`Test.cpp:182-185` 写死 `D:/Experiments_2025_spring/...`、`D:/LidarSet/...`，换机器跑不了。
4. **未参与编译的源文件**：`src/SingleTreeSegmentation/` 下 `SingleTimberDivision.cpp`、`SingleTreeSegmentation.cpp`、`Test.cpp` 各有一个 `int main`，`SingleTreeSegmentation.vcxproj:22` 只编译 `SingleTimberDivision.cpp`，另两个是未使用的旧版本，容易让读者误会。
5. **README 路径不对**：`Readme.md` 写的位置是 `IOandVisualization\IOandVisualization.cpp` 等，实际在 `src/` 下；Readme.md 带 UTF-8 BOM。

## 建议
不动代码，建议在 GitHub 上归档（只读展示，3 星用户仍可下载）。如要继续维护，可先用本机 v143 试一次构建，再处理第 3–4 项。

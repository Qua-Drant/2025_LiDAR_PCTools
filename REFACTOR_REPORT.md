# REFACTOR_REPORT：2025_LiDAR_PCTools

日期：2026-12-06｜分支：`refactor/auto-cleanup`（基于 `main` 的 `0b105692`）

## 分类
归档展示（2025 春 LiDAR 课程作业，PCL 点云处理与单木分割，C++/Visual Studio，3 星）。

## 检查级别
L2：Release x64 + Debug x64 全量构建 8/8 通过（`_checks/lidar_build.sh`），每个代码提交后都跑过。
本次核对的事实（与方案的前提略有出入，供 Justin 参考）：
- 仓库自带的预编译库是 vc141（如 `bin/boost_filesystem-vc141-mt-x64-1_69.dll`），但 `src/*/*.vcxproj` 写的工具集是 v143（30 处）和 v142（2 处），不是 v141。
- 本机 VS 18 Community 装有 v143（MSVC 14.44），v141–v143 二进制兼容，实测见下。

## 构建实测（2026-12-06）
- 本机 VS 18 Community（MSBuild，v143 / MSVC 14.44）直接构建 `src/src.sln` Release x64：8 个项目全部失败，`C1083` 找不到 `boost/preprocessor/debug/error.hpp`。
- 原因：`.gitignore` 的 `[Dd]ebug/`、`Win32/`、`ARM/` 不限位置，把 `inc/boost` 下 5 个目录共 22 个头文件挡在仓库外。
- 从 boostorg 官方 `boost-1.69.0` 标签取回这 22 个文件放到本地（未提交）后，Release x64、Debug x64 均 8/8 通过。
- Justin 批准后已提交这 22 个头文件并修正 `.gitignore`，现在开箱即可构建。

## 已做（每项单独提交）
1. README：改正模块路径，补 GroundMorphFilter、NoiseFilter、NormalCalculation、PCRegistration 4 个模块，去掉「先安装 PCL」等与自带依赖矛盾的说法，去掉 UTF-8 BOM。
2. README：写入实测的 x64 构建步骤和缺失 Boost 头文件的补法。
3. 补 MIT LICENSE（Qua-Drant，2025）。
4. 补 `THIRD_PARTY_NOTICES.md`。
5. README：说明 `--depth 1` 浅克隆和 sparse-checkout 只取 `src/`。

6. `.gitignore` 构建目录规则只限仓库根和 `src/`，补回 22 个 Boost 1.69.0 头文件，README、THIRD_PARTY_NOTICES 同步。
7. `SingleTimberDivision.cpp` 去掉写死的 `D:/` 路径，输入文件和输出目录改为命令行参数或交互输入。
8. 删掉未参与编译、各自带 `main` 的旧文件 `SingleTreeSegmentation.cpp`、`Test.cpp`。
9. 重新生成 `bin/SingleTreeSegmentation.exe`、`bin/SingleTreeSegmentation-gd.exe`，与新源码一致。

## 未做
- 效果截图：仓库里没有结果图，也没有示例数据，无法生成；同理无法验证运行结果，只验证了编译和「输入文件不存在」时的提示。
- H1、H2（改写历史）：需要强推，不做。

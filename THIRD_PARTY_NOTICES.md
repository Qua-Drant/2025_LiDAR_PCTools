# 第三方组件声明

本仓库自身代码（`src/`、`inc/NormalCal.h`、`tools/`、`tests/` 及两个 `.props` 属性表）以源码可见（source-available）许可协议 [MITNC-1.0（MIT + NO CLAUDE License）](LICENSE) 发布。
`inc/`、`lib/`、`bin/` 及 GitHub Release 压缩包中随附分发的第三方头文件、导入库和动态链接库（DLL）不属于 MITNC-1.0 授权范围，各自适用下表所列的许可证。版本号取自仓库内的头文件或库文件名；许可证全文以各项目官方发布为准。

| 组件 | 版本 | 许可证 | 仓库内位置 | 官方地址 |
|---|---|---|---|---|
| Point Cloud Library (PCL) | 1.11.1 | BSD-3-Clause | `inc/pcl`、`lib/pcl_*`、`bin/pcl_*` | https://github.com/PointCloudLibrary/pcl |
| Boost | 1.69 | Boost Software License 1.0 | `inc/boost`、`lib/*boost_*`、`bin/boost_*` | https://www.boost.org/ |
| Eigen | 3.3.7 | MPL-2.0（部分文件另有 BSD/LGPL 等声明，见源码头部） | `inc/Eigen` | https://eigen.tuxfamily.org/ |
| VTK | 8.2.0 | BSD-3-Clause | `inc/vtk-8.2`、`lib/vtk*`、`bin/vtk*` | https://vtk.org/ |
| OpenCV | 3.4.13 | BSD-3-Clause | `inc/opencv`、`inc/opencv2`、`lib/opencv_world3413*`、`bin/opencv_world3413*` | https://opencv.org/ |
| FLANN | 1.9.1 | BSD-3-Clause | `inc/flann` | https://github.com/flann-lib/flann |
| LZ4 | 1.10.0 | BSD-2-Clause（库部分） | `inc/lz4*.h`、`lib/liblz4_static.lib` | https://github.com/lz4/lz4 |
| LASlib（LAStools） | 221128 | LGPL-2.1 | `inc/las`、`lib/LASlib*`、`bin/LASlib*` | https://github.com/LAStools/LAStools |
| LASzip | 3.4.3 | LGPL-2.1 | `inc/las/laszip*`、`lib/laszip64*` | https://github.com/LASzip/LASzip |

## Boost 补回的头文件

`inc/boost/` 下以下 5 个目录共 22 个头文件，于 2026-12-06 从 Boost 官方仓库 boostorg 各子库的 `boost-1.69.0` 标签原样取回补入（此前被 `.gitignore` 误忽略），同样适用 Boost Software License 1.0：
`preprocessor/debug/`、`spirit/home/classic/debug/`（含 `impl/`）、`bimap/detail/debug/`、`thread/win32/`、`predef/hardware/simd/arm/`。

## LGPL-2.1 动态链接声明（LASlib、LASzip）

LASlib 与 LASzip 以 **GNU Lesser General Public License v2.1（LGPL-2.1）** 授权发布（许可证全文见 https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html ）。

1. **未修改动态链接**：本仓库 `bin/` 目录及 GitHub Release 二进制分发包（`2025_LiDAR_PCTools-*-win-x64.zip`）仅以未修改的动态链接库形式（`LASlib.dll`，调试环境另含 `LASlib-debug.dll`）供 `IOandVisualization.exe` 动态加载调用，未对 LASlib / LASzip 源码作任何修改，并随包附带 `LICENSE` 与本 `THIRD_PARTY_NOTICES.md`。
2. **源码获取与自由替换**：LASlib 与 LASzip 的完整源代码可从上表官方仓库（https://github.com/LAStools/LAStools 与 https://github.com/LASzip/LASzip ）免费获取；使用者可随时使用自行编译的同版本或 ABI 兼容版本 `LASlib.dll` 直接替换程序同目录下的同名动态库。

## VTK 内置的第三方组件

VTK 8.2 的 DLL（`bin/vtk*.dll`）中包含 VTK 自带的第三方库，如 zlib、libpng、libjpeg、libtiff、expat、freetype、HDF5、NetCDF、exodusII、libxml2、sqlite、jsoncpp、pugixml、lz4、lzma、ogg、theora、glew、gl2ps、libharu、proj、double-conversion、metaio、verdict、DICOMParser。它们各自的许可证见 VTK 8.2.0 源码 `ThirdParty/` 目录下对应子目录。

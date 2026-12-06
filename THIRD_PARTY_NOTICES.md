# 第三方组件声明

本仓库自身代码（`src/`、`inc/NormalCal.h`、两个 `.props` 属性表）以 [MIT License](LICENSE) 发布。
`inc/`、`lib/`、`bin/` 中随仓库分发的第三方头文件、库和 DLL 不属于 MIT 授权范围，各自适用下表所列的许可证。版本号取自仓库内的头文件或库文件名；许可证全文以各项目官方发布为准。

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

## LGPL 组件说明（LASlib、LASzip）

LASlib 和 LASzip 以 LGPL-2.1 发布。本仓库以 DLL（`bin/LASlib*.dll`）和库文件形式分发它们的未修改版本，源码可从上表官方地址获取。使用者可以用自己编译的同版本或兼容版本替换这些库文件。

## VTK 内置的第三方组件

VTK 8.2 的 DLL（`bin/vtk*.dll`）中包含 VTK 自带的第三方库，如 zlib、libpng、libjpeg、libtiff、expat、freetype、HDF5、NetCDF、exodusII、libxml2、sqlite、jsoncpp、pugixml、lz4、lzma、ogg、theora、glew、gl2ps、libharu、proj、double-conversion、metaio、verdict、DICOMParser。它们各自的许可证见 VTK 8.2.0 源码 `ThirdParty/` 目录下对应子目录。

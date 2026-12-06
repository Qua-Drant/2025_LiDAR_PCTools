#include "../common/cli_utils.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/octree/octree_search.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

using namespace std;
using namespace pcl;

void pclSorFilter(const PointCloud<PointXYZ>::Ptr& cloud,
    const int& k,
    const float& mult,
    PointCloud<PointXYZ>::Ptr& inliers,
    PointCloud<PointXYZ>::Ptr& outliers)
{
    StatisticalOutlierRemoval<PointXYZ> sor(true);
    sor.setInputCloud(cloud);
    sor.setMeanK(k);
    sor.setStddevMulThresh(mult);
    sor.filter(*inliers);

    PointIndices outlier_indices;
    sor.getRemovedIndices(outlier_indices);
    copyPointCloud(*cloud, outlier_indices, *outliers);
}

bool mySorFilter(const PointCloud<PointXYZ>::Ptr& cloud,
    int k,
    float mult,
    int index_type,
    int search_type,
    float radius,
    PointCloud<PointXYZ>::Ptr& inliers,
    PointCloud<PointXYZ>::Ptr& outliers)
{
    if (!cloud || cloud->empty())
        return false;
    if (index_type != 1 && index_type != 2)
    {
        cerr << "错误: 无效的索引方式（应为 1:kd树 或 2:octree）。" << endl;
        return false;
    }
    if (search_type != 1 && search_type != 2)
    {
        cerr << "错误: 无效的搜索方式（应为 1:KNN 或 2:半径搜索）。" << endl;
        return false;
    }
    if (search_type == 1 && k < 1)
    {
        cerr << "错误: KNN 的 K 值必须 >= 1。" << endl;
        return false;
    }
    if (search_type == 2 && radius <= 0.0f)
    {
        cerr << "错误: 半径搜索的半径必须 > 0。" << endl;
        return false;
    }

    vector<double> Kdistances;
    Kdistances.reserve(cloud->size());

    if (index_type == 1)
    {
        clock_t time0 = clock();
        KdTreeFLANN<PointXYZ> kdtree;
        kdtree.setInputCloud(cloud);
        clock_t time1 = clock();
        cout << "建立 kd 树耗时：" << (time1 - time0) / 1000.0 << "s。" << endl;

        if (search_type == 1)
        {
            for (size_t i = 0; i < cloud->size(); i++)
            {
                vector<int> nb_indices;
                vector<float> nb_distances;
                int found = kdtree.nearestKSearch(cloud->points[i], k, nb_indices, nb_distances);
                double distance = 0.0;
                for (int j = 0; j < found; j++)
                    distance += std::sqrt(std::max(0.0f, nb_distances[j]));
                Kdistances.push_back(found > 0 ? (distance / found) : 0.0);
            }
        }
        else
        {
            for (size_t i = 0; i < cloud->size(); i++)
            {
                vector<int> nb_indices;
                vector<float> nb_distances;
                int found = kdtree.radiusSearch(cloud->points[i], radius, nb_indices, nb_distances);
                double distance = 0.0;
                for (int j = 0; j < found; j++)
                    distance += std::sqrt(std::max(0.0f, nb_distances[j]));
                Kdistances.push_back(found > 0 ? (distance / found) : 0.0);
            }
        }
    }
    else
    {
        clock_t time0 = clock();
        octree::OctreePointCloudSearch<PointXYZ> octree(0.2f);
        octree.setInputCloud(cloud);
        octree.addPointsFromInputCloud();
        clock_t time1 = clock();
        cout << "建立 octree 耗时：" << (time1 - time0) / 1000.0 << "s。" << endl;

        if (search_type == 1)
        {
            for (size_t i = 0; i < cloud->size(); i++)
            {
                vector<int> nb_indices;
                vector<float> nb_distances;
                int found = octree.nearestKSearch(cloud->points[i], k, nb_indices, nb_distances);
                double distance = 0.0;
                for (int j = 0; j < found; j++)
                    distance += std::sqrt(std::max(0.0f, nb_distances[j]));
                Kdistances.push_back(found > 0 ? (distance / found) : 0.0);
            }
        }
        else
        {
            for (size_t i = 0; i < cloud->size(); i++)
            {
                vector<int> nb_indices;
                vector<float> nb_distances;
                int found = octree.radiusSearch(cloud->points[i], radius, nb_indices, nb_distances);
                double distance = 0.0;
                for (int j = 0; j < found; j++)
                    distance += std::sqrt(std::max(0.0f, nb_distances[j]));
                Kdistances.push_back(found > 0 ? (distance / found) : 0.0);
            }
        }
    }

    if (Kdistances.empty())
        return false;

    const double n = static_cast<double>(Kdistances.size());
    double meanKDist = accumulate(Kdistances.begin(), Kdistances.end(), 0.0) / n;
    double sqSum = inner_product(Kdistances.begin(), Kdistances.end(), Kdistances.begin(), 0.0);
    double variance = std::max(0.0, sqSum / n - meanKDist * meanKDist);
    double stddevKDist = std::sqrt(variance);
    double threshold = meanKDist + static_cast<double>(mult) * stddevKDist;

    inliers->clear();
    outliers->clear();
    for (size_t idx = 0; idx < cloud->size(); idx++)
    {
        if (Kdistances[idx] > threshold)
            outliers->push_back(cloud->points[idx]);
        else
            inliers->push_back(cloud->points[idx]);
    }
    return true;
}

// 用法：NoiseFilter.exe [输入PCD] [输出PCD] [K=10] [倍数=1.5] [--index kdtree|octree] [--search knn|radius] [--radius R] [--view]
int main(int argc, char* argv[])
{
    pctools::initConsoleUTF8();

    bool show_view = false;
    bool has_cli = (argc > 1);
    int index_type = 1;
    int search_type = 1;
    float radius = 0.0f;
    vector<string> pos_args;

    for (int i = 1; i < argc; ++i)
    {
        string arg = pctools::trimQuotesAndSpace(argv[i]);
        string low = pctools::toLowerASCII(arg);
        if (low == "--view" || low == "-v")
        {
            show_view = true;
        }
        else if (low == "--help" || low == "-h")
        {
            cout << "用法: NoiseFilter.exe [input.pcd] [output.pcd] [k=10] [mult=1.5] "
                 << "[--index kdtree|octree] [--search knn|radius] [--radius R] [--view]" << endl;
            return 0;
        }
        else if (low == "--index")
        {
            if (i + 1 >= argc)
            {
                cerr << "错误: --index 需要参数。" << endl;
                return 1;
            }
            string v = pctools::toLowerASCII(pctools::trimQuotesAndSpace(argv[++i]));
            if (v == "1" || v == "kdtree")
                index_type = 1;
            else if (v == "2" || v == "octree")
                index_type = 2;
            else
            {
                cerr << "错误: 无效的 --index 值: " << v << endl;
                return 1;
            }
        }
        else if (low == "--search")
        {
            if (i + 1 >= argc)
            {
                cerr << "错误: --search 需要参数。" << endl;
                return 1;
            }
            string v = pctools::toLowerASCII(pctools::trimQuotesAndSpace(argv[++i]));
            if (v == "1" || v == "knn")
                search_type = 1;
            else if (v == "2" || v == "radius")
                search_type = 2;
            else
            {
                cerr << "错误: 无效的 --search 值: " << v << endl;
                return 1;
            }
        }
        else if (low == "--radius")
        {
            if (i + 1 >= argc || !pctools::parseNumber(argv[++i], radius) || radius <= 0.0f)
            {
                cerr << "错误: --radius 必须为正数。" << endl;
                return 1;
            }
        }
        else if (!arg.empty() && arg[0] == '-')
        {
            cerr << "未知参数: " << arg << endl;
            return 1;
        }
        else
        {
            pos_args.push_back(arg);
        }
    }

    if (has_cli && (pos_args.size() < 2 || pos_args.size() > 4))
    {
        cerr << "用法: NoiseFilter.exe <input.pcd> <output.pcd> [k=10] [mult=1.5] "
             << "[--index kdtree|octree] [--search knn|radius] [--radius R] [--view]" << endl;
        return 1;
    }

    string infpath;
    string outfpath;
    int k = 10;
    float mult = 1.5f;

    if (has_cli)
    {
        infpath = pos_args[0];
        outfpath = pos_args[1];
        if (pos_args.size() >= 3 && (!pctools::parseNumber(pos_args[2], k) || k < 1))
        {
            cerr << "错误: 无效的 K 值: " << pos_args[2] << endl;
            return 1;
        }
        if (pos_args.size() >= 4 && (!pctools::parseNumber(pos_args[3], mult) || mult <= 0.0f))
        {
            cerr << "错误: 无效的标准差倍数: " << pos_args[3] << endl;
            return 1;
        }
        if (search_type == 2 && radius <= 0.0f)
        {
            cerr << "错误: 半径搜索模式需通过 --radius 指定正数半径。" << endl;
            return 1;
        }
    }
    else
    {
        if (!pctools::readInteractiveLine("请输入要读取的PCD点云文件路径：", infpath))
        {
            cerr << "错误: 输入文件路径为空。" << endl;
            return 1;
        }
    }

    PointCloud<PointXYZ>::Ptr cloud(new PointCloud<PointXYZ>);
    if (io::loadPCDFile<PointXYZ>(infpath, *cloud) == -1 || cloud->empty())
    {
        PCL_ERROR("读取点云失败或点云为空\n");
        return 1;
    }
    cout << "读取点云成功！点数: " << cloud->size() << endl;

    if (!has_cli)
    {
        if (!pctools::readInteractiveNumber("请输入KNN邻近搜索的K值：", k) || k < 1)
        {
            cerr << "错误: 无效的 K 值。" << endl;
            return 1;
        }
        if (!pctools::readInteractiveNumber("请输入视为噪声的中误差倍数：", mult) || mult <= 0.0f)
        {
            cerr << "错误: 无效的中误差倍数。" << endl;
            return 1;
        }
        if (!pctools::readInteractiveNumber("请选择建立索引的方式: 1.kd树索引 2.octree索引", index_type))
        {
            cerr << "错误: 无效的索引方式。" << endl;
            return 1;
        }
        if (!pctools::readInteractiveNumber("请选择搜索方式：1.KNN搜索 2.半径搜索", search_type))
        {
            cerr << "错误: 无效的搜索方式。" << endl;
            return 1;
        }
        if (search_type == 2)
        {
            // 在点循环外一次性读取搜索半径
            if (!pctools::readInteractiveNumber("请输入半径搜索的半径：", radius) || radius <= 0.0f)
            {
                cerr << "错误: 搜索半径必须为正数。" << endl;
                return 1;
            }
        }
    }

    cout << "正在估算噪声点..." << endl;
    PointCloud<PointXYZ>::Ptr inliers(new PointCloud<PointXYZ>);
    PointCloud<PointXYZ>::Ptr outliers(new PointCloud<PointXYZ>);

    clock_t time0 = clock();
    if (!mySorFilter(cloud, k, mult, index_type, search_type, radius, inliers, outliers))
    {
        return 1;
    }
    clock_t time1 = clock();
    cout << "共耗时：" << (time1 - time0) / 1000.0 << "s。保留点数: "
         << inliers->size() << "，剔除噪声点: " << outliers->size() << endl;

    if (!has_cli)
    {
        if (!pctools::readInteractiveLine("请输入要保存的PCD文件路径：", outfpath))
        {
            cerr << "错误: 输出文件路径为空。" << endl;
            return 1;
        }
    }

    if (inliers->empty() || io::savePCDFile(outfpath, *inliers) == -1)
    {
        cerr << "错误: 保存去噪点云失败: " << outfpath << endl;
        return 1;
    }
    cout << "保存成功！" << endl;

    if (!has_cli)
    {
        if (!pctools::readInteractiveYesNo("是否需要可视化？（y/n）", show_view))
        {
            cerr << "错误: 无效的可视化选项。" << endl;
            return 1;
        }
    }

    if (show_view)
    {
        visualization::PCLVisualizer::Ptr viewer(new visualization::PCLVisualizer("Cloud Viewer1"));
        viewer->setBackgroundColor(0.5, 1.0, 1.0);
        visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color2(inliers, 0, 0, 255);
        viewer->addPointCloud(inliers, cloud_color2, "PointCloud");
        visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color(outliers, 255, 0, 0);
        viewer->addPointCloud(outliers, cloud_color, "PointCloud2");
        viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud");
        viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud2");
        viewer->addCoordinateSystem();
        viewer->spin();
    }
    return 0;
}

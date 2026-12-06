#include "../common/cli_utils.h"

#include <algorithm>
#include <cfloat>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <vector>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

using namespace std;
using namespace pcl;

// KdTreeFLANN::nearestKSearch 返回欧氏距离的平方，0.01 m^2 对应欧氏距离阈值 0.1 m
constexpr float DIS_THRESH_SQ = 0.01f;

PointCloud<PointXYZL>::Ptr readLabeldPointCloudfromTXT(const string& fpath)
{
    cout << endl << "  --> 正在读取 【" << fpath << "】..." << endl;
    PointCloud<PointXYZL>::Ptr cloud(new PointCloud<PointXYZL>);
    ifstream infile(fpath);
    if (!infile.is_open())
    {
        cerr << "      无法打开文件【" << fpath << "】" << endl;
        return NULL;
    }

    double x, y, z, label;
    while (infile >> x >> y >> z >> label)
    {
        PointXYZL p;
        p.x = static_cast<float>(x);
        p.y = static_cast<float>(y);
        p.z = static_cast<float>(z);
        p.label = static_cast<uint32_t>(label > 0 ? int(label) : 0);
        cloud->push_back(p);
    }

    if (cloud->empty())
    {
        cerr << "      点云读取结果为空！" << endl;
        return NULL;
    }
    return cloud;
}

int checkTXTFileName(const string& fpath)
{
    return pctools::hasExtensionCI(fpath, ".txt") ? 1 : 0;
}

bool PointbasedEvaluation(const PointCloud<PointXYZL>::Ptr& res_cloud,
    const PointCloud<PointXYZL>::Ptr& gt_cloud,
    const string& out_dir)
{
    vector<int> TP, FP, FN;
    KdTreeFLANN<PointXYZL>::Ptr kdtree(new KdTreeFLANN<PointXYZL>);
    kdtree->setInputCloud(res_cloud);

    cout << endl << "  -->正在进行基于点的精度计算..." << endl;
    int process = 0;
    int psize = static_cast<int>(gt_cloud->size());
    for (int i = 0; i < psize; i++)
    {
        const PointXYZL& gt_p = gt_cloud->points[i];
        vector<int> indices;
        vector<float> dises;
        if (kdtree->nearestKSearch(gt_p, 1, indices, dises) <= 0)
        {
            if (gt_p.label > 0)
                FN.push_back(i);
            continue;
        }
        const PointXYZL& res_p = res_cloud->points[indices[0]];

        if (gt_p.label > 0)
        {
            if (dises[0] > DIS_THRESH_SQ)
                FN.push_back(i);
            else if (res_p.label > 0)
                TP.push_back(i);
            else
                FN.push_back(i);
        }
        else
        {
            if (dises[0] <= DIS_THRESH_SQ && res_p.label > 0)
                FP.push_back(i);
        }

        int pro = int(static_cast<float>(i) / psize * 10);
        if (pro > process)
        {
            process = pro;
            cout << "   " << process * 10 << "%";
        }
    }
    cout << "   100%";

    float precision = (TP.size() + FP.size() > 0)
        ? (static_cast<float>(TP.size()) / static_cast<float>(TP.size() + FP.size()))
        : 0.0f;
    float recall = (TP.size() + FN.size() > 0)
        ? (static_cast<float>(TP.size()) / static_cast<float>(TP.size() + FN.size()))
        : 0.0f;
    float F_score = (precision + recall > 0.0f)
        ? (2.0f * precision * recall / (precision + recall))
        : 0.0f;

    cout.precision(4);
    cout << endl
         << "      ------------基于点的精度评价结果--------------------------" << endl
         << "         precision = " << precision * 100 << "%" << endl
         << "         recall  = " << recall * 100 << "%" << endl
         << "         F-score  = " << F_score * 100 << "%" << endl
         << "      ---------------------------------------------------------" << endl;

    PointCloud<PointXYZ>::Ptr TP_cloud(new PointCloud<PointXYZ>());
    PointCloud<PointXYZ>::Ptr FP_cloud(new PointCloud<PointXYZ>());
    PointCloud<PointXYZ>::Ptr FN_cloud(new PointCloud<PointXYZ>());
    copyPointCloud(*gt_cloud, TP, *TP_cloud);
    copyPointCloud(*gt_cloud, FP, *FP_cloud);
    copyPointCloud(*gt_cloud, FN, *FN_cloud);

    cout << endl << "  --> 正在保存精度评定结果..." << endl;
    string dir = pctools::ensureTrailingSlash(out_dir);
    if (!TP_cloud->empty() && io::savePCDFile(dir + "point_based_true_positive.pcd", *TP_cloud) == -1)
        return false;
    if (!FP_cloud->empty() && io::savePCDFile(dir + "point_based_false_positive.pcd", *FP_cloud) == -1)
        return false;
    if (!FN_cloud->empty() && io::savePCDFile(dir + "point_based_false_negative.pcd", *FN_cloud) == -1)
        return false;
    cout << endl << "  --> 完成！" << endl;
    return true;
}

struct Tree
{
    Tree()
    {
        pts = NULL;
        min_p = PointXYZ(numeric_limits<float>::max(), numeric_limits<float>::max(), numeric_limits<float>::max());
        max_p = PointXYZ(numeric_limits<float>::lowest(), numeric_limits<float>::lowest(), numeric_limits<float>::lowest());
    }
    PointCloud<PointXYZL>::Ptr pts;
    PointXYZ min_p;
    PointXYZ max_p;
    PointXYZ centroid;
};

vector<Tree> getTrees(const PointCloud<PointXYZL>::Ptr& cloud)
{
    map<int, vector<int>> trees;
    for (int i = 0; i < static_cast<int>(cloud->size()); i++)
    {
        int label = static_cast<int>(cloud->points[i].label);
        if (label == 0)
            continue;
        trees[label].push_back(i);
    }

    vector<Tree> Ts;
    for (auto itr = trees.begin(); itr != trees.end(); ++itr)
    {
        if (itr->second.size() < 20)
            continue;
        PointCloud<PointXYZL>::Ptr pts(new PointCloud<PointXYZL>());
        PointCloud<PointXYZ>::Ptr pts_xyz(new PointCloud<PointXYZ>());
        copyPointCloud(*cloud, itr->second, *pts);
        copyPointCloud(*cloud, itr->second, *pts_xyz);

        PointXYZ minp, maxp;
        getMinMax3D(*pts_xyz, minp, maxp);
        Eigen::Vector4f centroid;
        compute3DCentroid(*pts_xyz, centroid);

        Tree a_tree;
        a_tree.pts = pts;
        a_tree.min_p = minp;
        a_tree.max_p = maxp;
        a_tree.centroid = PointXYZ(centroid[0], centroid[1], centroid[2]);
        Ts.push_back(a_tree);
    }
    return Ts;
}

int areSameTrees(const Tree& ref_tree, const Tree& test_tree)
{
    if (ref_tree.min_p.x >= test_tree.max_p.x || ref_tree.max_p.x <= test_tree.min_p.x ||
        ref_tree.min_p.y >= test_tree.max_p.y || ref_tree.max_p.y <= test_tree.min_p.y ||
        ref_tree.min_p.z >= test_tree.max_p.z || ref_tree.max_p.z <= test_tree.min_p.z)
        return 0;

    KdTreeFLANN<PointXYZL>::Ptr kdtree(new KdTreeFLANN<PointXYZL>);
    kdtree->setInputCloud(ref_tree.pts);

    int num = 0;
    vector<int> nb_indices;
    vector<float> nb_distances;
    for (size_t i = 0; i < test_tree.pts->size(); i++)
    {
        if (kdtree->nearestKSearch(test_tree.pts->points[i], 1, nb_indices, nb_distances) > 0 &&
            nb_distances[0] < DIS_THRESH_SQ)
            num++;
    }

    float overlap1 = static_cast<float>(num) / static_cast<float>(ref_tree.pts->size());
    float overlap2 = static_cast<float>(num) / static_cast<float>(test_tree.pts->size());
    return (overlap1 >= 0.5f && overlap2 >= 0.5f) ? 1 : 0;
}

bool ObjectbasedEvaluation(const PointCloud<PointXYZL>::Ptr& res_cloud,
    const PointCloud<PointXYZL>::Ptr& gt_cloud,
    const string& out_dir)
{
    vector<Tree> res_trees = getTrees(res_cloud);
    vector<Tree> gt_trees = getTrees(gt_cloud);

    PointCloud<PointXYZ>::Ptr res_tree_centroids(new PointCloud<PointXYZ>());
    PointCloud<PointXYZ>::Ptr gt_tree_centroids(new PointCloud<PointXYZ>());
    for (size_t i = 0; i < res_trees.size(); i++)
        res_tree_centroids->push_back(res_trees[i].centroid);
    for (size_t i = 0; i < gt_trees.size(); i++)
        gt_tree_centroids->push_back(gt_trees[i].centroid);

    int TP = 0, FN = 0, FP = 0;
    PointCloud<PointXYZL>::Ptr TP_cloud(new PointCloud<PointXYZL>());
    PointCloud<PointXYZL>::Ptr FP_cloud(new PointCloud<PointXYZL>());
    PointCloud<PointXYZL>::Ptr FN_cloud(new PointCloud<PointXYZL>());

    KdTreeFLANN<PointXYZ>::Ptr kdtree(new KdTreeFLANN<PointXYZ>);
    if (!res_tree_centroids->empty())
        kdtree->setInputCloud(res_tree_centroids);

    cout << endl << "  -->正在进行基于对象的精度计算..." << endl;
    int process = 0;
    int tsize = static_cast<int>(gt_trees.size());
    vector<bool> res_flags(res_trees.size(), false);
    for (int i = 0; i < tsize; i++)
    {
        int same_trees = 0;
        if (!res_trees.empty())
        {
            vector<int> indices;
            vector<float> distances;
            int k_search = std::min<int>(static_cast<int>(res_trees.size()), 5);
            int found = kdtree->nearestKSearch(gt_tree_centroids->points[i], k_search, indices, distances);
            for (int j = 0; j < found; j++)
            {
                int cand = indices[j];
                if (!res_flags[cand] && areSameTrees(gt_trees[i], res_trees[cand]) == 1)
                {
                    same_trees = 1;
                    res_flags[cand] = true;
                    break;
                }
            }
        }

        if (same_trees == 1)
        {
            TP++;
            TP_cloud->insert(TP_cloud->end(), gt_trees[i].pts->begin(), gt_trees[i].pts->end());
        }
        else
        {
            FN++;
            FN_cloud->insert(FN_cloud->end(), gt_trees[i].pts->begin(), gt_trees[i].pts->end());
        }

        int pro = int(static_cast<float>(i) / std::max(1, tsize) * 10);
        if (pro > process)
        {
            process = pro;
            cout << "  " << process * 10 << "%";
        }
    }

    for (size_t i = 0; i < res_flags.size(); i++)
    {
        if (res_flags[i])
            continue;
        FP++;
        FP_cloud->insert(FP_cloud->end(), res_trees[i].pts->begin(), res_trees[i].pts->end());
    }
    cout << "  100%";

    float precision = (TP + FP > 0) ? (static_cast<float>(TP) / static_cast<float>(TP + FP)) : 0.0f;
    float recall = (TP + FN > 0) ? (static_cast<float>(TP) / static_cast<float>(TP + FN)) : 0.0f;
    float F_score = (precision + recall > 0.0f) ? (2.0f * precision * recall / (precision + recall)) : 0.0f;
    cout.precision(4);
    cout << endl
         << "      ------------基于对象的精度评价结果------------------------" << endl
         << "         No. of TP = " << TP << endl
         << "         No. of FP = " << FP << endl
         << "         No. of FN = " << FN << endl
         << "         precision = " << precision * 100 << "%" << endl
         << "         recall  = " << recall * 100 << "%" << endl
         << "         F-score  = " << F_score * 100 << "%" << endl
         << "      ---------------------------------------------------------" << endl;

    cout << endl << "  --> 正在保存精度评定结果..." << endl;
    string dir = pctools::ensureTrailingSlash(out_dir);
    if (TP_cloud->empty())
        cout << " TP为0!" << endl;
    else if (io::savePCDFile(dir + "object_based_true_positive.pcd", *TP_cloud) == -1)
        return false;

    if (FP_cloud->empty())
        cout << "FP为0！" << endl;
    else if (io::savePCDFile(dir + "object_based_false_positive.pcd", *FP_cloud) == -1)
        return false;

    if (FN_cloud->empty())
        cout << " FN为0！" << endl;
    else if (io::savePCDFile(dir + "object_based_false_negative.pcd", *FN_cloud) == -1)
        return false;

    cout << endl << "  --> 完成！" << endl;
    return true;
}

// 用法：TreeDetectionEvaluation.exe [提取结果.txt] [真值.txt] [输出目录] [--mode both|point|object]
int main(int argc, char* argv[])
{
    pctools::initConsoleUTF8();

    bool has_cli = (argc > 1);
    string mode = "both";
    vector<string> pos_args;
    for (int i = 1; i < argc; ++i)
    {
        string arg = pctools::trimQuotesAndSpace(argv[i]);
        string low = pctools::toLowerASCII(arg);
        if (low == "--help" || low == "-h")
        {
            cout << "用法: TreeDetectionEvaluation.exe [result.txt] [gt.txt] [output_dir] [--mode both|point|object]" << endl;
            return 0;
        }
        else if (low == "--mode")
        {
            if (i + 1 >= argc)
            {
                cerr << "错误: --mode 需要参数（both / point / object）。" << endl;
                return 1;
            }
            mode = pctools::toLowerASCII(pctools::trimQuotesAndSpace(argv[++i]));
            if (mode != "both" && mode != "point" && mode != "object")
            {
                cerr << "错误: 无效的评估模式: " << mode << endl;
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

    if (has_cli && (pos_args.size() < 2 || pos_args.size() > 3))
    {
        cerr << "用法: TreeDetectionEvaluation.exe <result.txt> <gt.txt> [output_dir] [--mode both|point|object]" << endl;
        return 1;
    }

    string res_file;
    string gt_file;
    string cli_out_dir;
    if (has_cli)
    {
        res_file = pos_args[0];
        gt_file = pos_args[1];
        if (pos_args.size() >= 3)
            cli_out_dir = pos_args[2];
    }
    else
    {
        cout << " -------------请按照指示操作--------------" << endl;
        if (!pctools::readInteractiveLine("  请输入树木提取结果文件（txt)：", res_file))
        {
            cerr << "  错误：结果文件路径为空！" << endl;
            return 1;
        }
    }

    if (checkTXTFileName(res_file) != 1)
    {
        cerr << "  提示：输入的不是 .txt 文件！" << endl;
        return 1;
    }

    if (!has_cli)
    {
        if (!pctools::readInteractiveLine("  请输入树木提取真值文件（txt)：", gt_file))
        {
            cerr << "  错误：真值文件路径为空！" << endl;
            return 1;
        }
    }

    if (checkTXTFileName(gt_file) != 1)
    {
        cerr << "  提示：输入的不是 .txt 文件！" << endl;
        return 1;
    }

    PointCloud<PointXYZL>::Ptr res_cloud = readLabeldPointCloudfromTXT(res_file);
    if (res_cloud == NULL)
        return 1;

    PointCloud<PointXYZL>::Ptr gt_cloud = readLabeldPointCloudfromTXT(gt_file);
    if (gt_cloud == NULL)
        return 1;

    if (has_cli)
    {
        if (mode == "both" || mode == "point")
        {
            if (!PointbasedEvaluation(res_cloud, gt_cloud, cli_out_dir))
                return 1;
        }
        if (mode == "both" || mode == "object")
        {
            if (!ObjectbasedEvaluation(res_cloud, gt_cloud, cli_out_dir))
                return 1;
        }
        return 0;
    }

    bool do_point = false;
    if (!pctools::readInteractiveYesNo("  是否进行基于点的精度评定？是（y），否（n）", do_point))
        return 1;
    if (do_point)
    {
        string dir;
        pctools::readOptionalInteractiveLine("  --> 请输入精度评定结果的保存路径（文件夹，直接回车保存至当前目录）:", dir);
        if (!PointbasedEvaluation(res_cloud, gt_cloud, dir))
            return 1;
    }

    bool do_object = false;
    if (!pctools::readInteractiveYesNo("  是否进行基于对象的精度评定？是（y），否（n）", do_object))
        return 1;
    if (do_object)
    {
        string dir;
        pctools::readOptionalInteractiveLine("  --> 请输入精度评定结果的保存路径（文件夹，直接回车保存至当前目录）:", dir);
        if (!ObjectbasedEvaluation(res_cloud, gt_cloud, dir))
            return 1;
    }

    return 0;
}

#include "../common/cli_utils.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <pcl/common/io.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <NormalCal.h>

using namespace std;
using namespace pcl;

// 计算点云协方差几何特征并保存到 TXT 文件
bool covarianceFeatures(const PointCloud<PointXYZ>::Ptr& cloud,
	const int& k_neighbours,
	const string& txt_file_path,
	vector<float>& curvature,
	vector<float>& linearity,
	vector<float>& planarity,
	vector<float>& scattering)
{
	ofstream of(txt_file_path);
	if (!of.is_open())
	{
		cerr << "错误: 无法打开特征输出文件: " << txt_file_path << endl;
		return false;
	}

	curvature.clear();
	linearity.clear();
	planarity.clear();
	scattering.clear();

	KdTreeFLANN<PointXYZ>::Ptr kdtree(new KdTreeFLANN<PointXYZ>);
	kdtree->setInputCloud(cloud);

	for (const auto& point : *cloud)
	{
		vector<int> KNNIndices;
		vector<float> KNNSquaredDistances;
		if (kdtree->nearestKSearch(point, k_neighbours, KNNIndices, KNNSquaredDistances) >= 3)
		{
			PointCloud<PointXYZ>::Ptr nb_cloud(new PointCloud<PointXYZ>);
			copyPointCloud(*cloud, KNNIndices, *nb_cloud);

			Vector4f centroid;
			Matrix3f covariance;
			compute3DCentroid(*nb_cloud, centroid);
			computeCovarianceMatrix(*nb_cloud, centroid, covariance);

			SelfAdjointEigenSolver<Matrix3f> eigen_solver(covariance, ComputeEigenvectors);
			Vector3f eigenValues = eigen_solver.eigenvalues();

			double l3 = std::max(0.0, static_cast<double>(eigenValues(0)));
			double l2 = std::max(0.0, static_cast<double>(eigenValues(1)));
			double l1 = std::max(0.0, static_cast<double>(eigenValues(2)));
			double sum = l1 + l2 + l3;

			curvature.push_back(sum > 1e-12 ? static_cast<float>(l3 / sum) : 0.0f);
			linearity.push_back(l1 > 1e-12 ? static_cast<float>((l1 - l2) / l1) : 0.0f);
			planarity.push_back(l1 > 1e-12 ? static_cast<float>((l2 - l3) / l1) : 0.0f);
			scattering.push_back(l1 > 1e-12 ? static_cast<float>(l3 / l1) : 0.0f);
		}
		else
		{
			curvature.push_back(0.0f);
			linearity.push_back(0.0f);
			planarity.push_back(0.0f);
			scattering.push_back(0.0f);
		}

		of << point.x << "\t" << point.y << "\t" << point.z << "\t"
		   << curvature.back() << "\t" << linearity.back() << "\t"
		   << planarity.back() << "\t" << scattering.back() << "\n";
	}
	return of.good();
}

bool saveNormalsOutput(const string& outpath,
	const PointCloud<PointXYZ>::Ptr& cloud,
	const PointCloud<Normal>::Ptr& normals)
{
	if (pctools::hasExtensionCI(outpath, ".pcd"))
	{
		PointCloud<PointNormal>::Ptr cloud_normals(new PointCloud<PointNormal>);
		concatenateFields(*cloud, *normals, *cloud_normals);
		return io::savePCDFileASCII(outpath, *cloud_normals) != -1;
	}

	ofstream ofs(outpath);
	if (!ofs.is_open())
	{
		cerr << "错误: 无法写入法向量文件: " << outpath << endl;
		return false;
	}
	for (size_t i = 0; i < cloud->size() && i < normals->size(); ++i)
	{
		const auto& p = cloud->points[i];
		const auto& n = normals->points[i];
		ofs << p.x << "\t" << p.y << "\t" << p.z << "\t"
			<< n.normal_x << "\t" << n.normal_y << "\t" << n.normal_z << "\t"
			<< n.curvature << "\n";
	}
	return ofs.good();
}

// 用法：NormalCalculation.exe [输入PCD] [K] [输出.pcd/.txt] [--method pca|ls] [--features feat.txt] [--view]
int main(int argc, char* argv[])
{
	pctools::initConsoleUTF8();

	bool show_view = false;
	bool has_cli = (argc > 1);
	string method = "pca";
	string features_out;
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
			cout << "用法: NormalCalculation.exe [input.pcd] [k] [output.pcd|output.txt] "
				 << "[--method pca|ls] [--features feat.txt] [--view]" << endl;
			return 0;
		}
		else if (low == "--method")
		{
			if (i + 1 >= argc)
			{
				cerr << "错误: --method 需要参数（pca 或 ls）。" << endl;
				return 1;
			}
			method = pctools::toLowerASCII(pctools::trimQuotesAndSpace(argv[++i]));
			if (method != "pca" && method != "ls")
			{
				cerr << "错误: 无效的法向量方法 '" << method << "'（支持 pca 或 ls）。" << endl;
				return 1;
			}
		}
		else if (low == "--features")
		{
			if (i + 1 >= argc)
			{
				cerr << "错误: --features 需要输出路径参数。" << endl;
				return 1;
			}
			features_out = pctools::trimQuotesAndSpace(argv[++i]);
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
		cerr << "用法: NormalCalculation.exe <input.pcd> <k> [output.pcd|output.txt] "
			 << "[--method pca|ls] [--features feat.txt] [--view]" << endl;
		return 1;
	}

	string infpath;
	int k = 10;
	string outpath;
	if (has_cli)
	{
		infpath = pos_args[0];
		if (!pctools::parseNumber(pos_args[1], k) || k < 3)
		{
			cerr << "错误: K 值必须为 >= 3 的整数。" << endl;
			return 1;
		}
		if (pos_args.size() >= 3)
			outpath = pos_args[2];
	}
	else
	{
		if (!pctools::readInteractiveLine("请输入需要读取的PCD点云文件路径：", infpath))
		{
			cerr << "错误: 输入文件路径为空。" << endl;
			return 1;
		}
	}

	PointCloud<PointXYZ>::Ptr cloud(new PointCloud<PointXYZ>);
	if (io::loadPCDFile(infpath, *cloud) == -1 || cloud->size() < 3)
	{
		PCL_ERROR("读取点云失败或点数不足 3 点！\n");
		return 1;
	}
	cout << "读取点云成功！点数: " << cloud->size() << endl;

	if (!has_cli)
	{
		if (!pctools::readInteractiveNumber("请输入KNN搜索的K值：", k) || k < 3)
		{
			cerr << "错误: K 值必须为 >= 3 的整数。" << endl;
			return 1;
		}
		pctools::readOptionalInteractiveLine("请输入法向量结果保存路径（.pcd 或 .txt，直接回车跳过保存）：", outpath);
	}

	PointCloud<Normal>::Ptr normals(new PointCloud<Normal>);
	cout << "正在计算法向量 (" << method << ")..." << endl;
	clock_t time0 = clock();
	if (method == "ls")
		IsNormal(cloud, k, normals);
	else
		pcaNormal(cloud, k, normals);
	clock_t time1 = clock();
	cout << "共耗时：" << (time1 - time0) / 1000.0 << "s." << endl;

	bool skip_vis_prompt = false;
	if (!outpath.empty())
	{
		string low_out = pctools::toLowerASCII(outpath);
		if (!has_cli && (low_out == "n" || low_out == "no"))
		{
			show_view = false;
			skip_vis_prompt = true;
		}
		else if (!has_cli && (low_out == "y" || low_out == "yes"))
		{
			show_view = true;
			skip_vis_prompt = true;
		}
		else
		{
			if (!saveNormalsOutput(outpath, cloud, normals))
				return 1;
			cout << "法向量结果已保存至: " << outpath << endl;
		}
	}

	if (!features_out.empty())
	{
		vector<float> curvature, linearity, planarity, scattering;
		if (!covarianceFeatures(cloud, k, features_out, curvature, linearity, planarity, scattering))
			return 1;
		cout << "协方差特征已保存至: " << features_out << endl;
	}

	if (!has_cli && !skip_vis_prompt)
	{
		if (!pctools::readInteractiveYesNo("是否可视化点云？ (y/n)", show_view))
		{
			cerr << "错误: 无效的可视化选项。" << endl;
			return 1;
		}
	}

	if (show_view)
	{
		boost::shared_ptr<visualization::PCLVisualizer> viewer(new visualization::PCLVisualizer("Cloud Viewer"));
		viewer->setBackgroundColor(0.5, 1.0, 1.0);
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color(cloud, 0, 125, 255);
		viewer->addPointCloud(cloud, cloud_color, "PointCloud");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud");
		viewer->addPointCloudNormals<PointXYZ, Normal>(cloud, normals, 20, 0.1, "normals");
		viewer->addText("normals", 180, 180);
		viewer->addCoordinateSystem();
		viewer->spin();
	}

	return 0;
}

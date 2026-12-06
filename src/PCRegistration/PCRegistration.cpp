#include "../common/cli_utils.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <Eigen/Eigenvalues>
#include <pcl/features/normal_3d.h>
#include <pcl/features/pfh.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <pcl/registration/correspondence_estimation.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

using namespace std;
using namespace pcl;
using namespace Eigen;

int solveTransform(const PointCloud<PointXYZ>::Ptr& cloud_target,	// 待配准点云
	const PointCloud<PointXYZ>::Ptr& cloud_source,	// 参考点云
	MatrixXd& R, VectorXd& T)
{
	if (!cloud_target || !cloud_source || cloud_target->size() < 3 || cloud_target->size() != cloud_source->size())
		return 0;

	const size_t n = cloud_target->size();
	MatrixXd matrix_target(3, n);
	MatrixXd matrix_source(3, n);
	for (size_t i = 0; i < n; i++)
		matrix_target.col(i) = Vector3d(cloud_target->points[i].x, cloud_target->points[i].y, cloud_target->points[i].z);
	for (size_t i = 0; i < n; i++)
		matrix_source.col(i) = Vector3d(cloud_source->points[i].x, cloud_source->points[i].y, cloud_source->points[i].z);

	VectorXd meanT = matrix_target.rowwise().mean();
	VectorXd meanS = matrix_source.rowwise().mean();
	MatrixXd ReT = matrix_target.colwise() - meanT;
	MatrixXd ReS = matrix_source.colwise() - meanS;

	MatrixXd H = ReT * ReS.transpose();
	JacobiSVD<MatrixXd> svd(H, ComputeFullU | ComputeFullV);
	MatrixXd U = svd.matrixU();
	MatrixXd V = svd.matrixV();

	double det = ((V * U.transpose()).determinant() < 0.0) ? -1.0 : 1.0;
	Vector3d diagVec(1.0, 1.0, det);
	R = V * diagVec.asDiagonal() * U.transpose();
	T = meanS - R * meanT;
	return 1;
}

void estimateKeypoints(const PointCloud<PointXYZ>::Ptr& cloud,
	const float& curvature_threshold,
	const float& keypoint_resolution,
	const PointCloud<Normal>::Ptr& normals,
	PointCloud<PointXYZ>::Ptr& keypoints)
{
	keypoints->clear();
	for (size_t i = 0; i < cloud->size() && i < normals->size(); i++)
	{
		if (std::isfinite(normals->points[i].curvature) && normals->points[i].curvature > curvature_threshold)
			keypoints->push_back(cloud->points[i]);
	}
	if (keypoints->empty())
		return;

	PointCloud<PointXYZ> filtered;
	VoxelGrid<PointXYZ> voxel;
	voxel.setInputCloud(keypoints);
	voxel.setLeafSize(keypoint_resolution, keypoint_resolution, keypoint_resolution);
	voxel.filter(filtered);
	*keypoints = std::move(filtered);
}

void computePFHFeatures(const PointCloud<PointXYZ>::Ptr& cloud,
	const PointCloud<Normal>::Ptr& normals,
	const PointCloud<PointXYZ>::Ptr& keypoints,
	const int& k,
	PointCloud<PFHSignature125>::Ptr& features)
{
	features->clear();
	search::KdTree<PointXYZ>::Ptr tree(new search::KdTree<PointXYZ>());
	tree->setInputCloud(cloud);
	PFHEstimation<PointXYZ, Normal, PFHSignature125> pfh_estimation;
	for (size_t i = 0; i < keypoints->size(); i++)
	{
		const PointXYZ& search_p = (*keypoints)[i];
		vector<int> nb_indices;
		vector<float> nb_distances;
		if (tree->nearestKSearch(search_p, k, nb_indices, nb_distances) <= 0)
			continue;

		VectorXf f(125);
		pfh_estimation.computePointPFHSignature(*cloud, *normals, nb_indices, 5, f);

		PFHSignature125 f125;
		for (int j = 0; j < 125; j++)
			f125.histogram[j] = f(j);
		features->push_back(f125);
	}
}

void transformPointCloud(const PointCloud<PointXYZ>::Ptr& cloud_in,
	PointCloud<PointXYZ>::Ptr& cloud_out,
	const MatrixXd& R, const VectorXd& T)
{
	Matrix3d R3 = R.block<3, 3>(0, 0);
	Vector3d T3 = T.head<3>();
	PointCloud<PointXYZ>::Ptr result(new PointCloud<PointXYZ>());
	result->points.reserve(cloud_in->size());
	for (size_t i = 0; i < cloud_in->size(); i++)
	{
		Vector3d p(cloud_in->points[i].x, cloud_in->points[i].y, cloud_in->points[i].z);
		Vector3d pt = R3 * p + T3;
		result->points.emplace_back(
			static_cast<float>(pt(0)),
			static_cast<float>(pt(1)),
			static_cast<float>(pt(2)));
	}
	result->width = static_cast<uint32_t>(result->points.size());
	result->height = 1;
	result->is_dense = cloud_in->is_dense;
	cloud_out = result;
}

int countIdenticalPoints(
	const PointCloud<PointXYZ>::Ptr& cloud,
	const search::KdTree<PointXYZ>::Ptr& tree,
	const float& dis_tolerance)
{
	int count = 0;
	vector<int> nn_indices(1);
	vector<float> nn_distances(1);
	float tolerance_sq = dis_tolerance * dis_tolerance;
	for (const auto& p : cloud->points)
	{
		if (tree->nearestKSearch(p, 1, nn_indices, nn_distances) > 0 && nn_distances[0] < tolerance_sq)
			count++;
	}
	return count;
}

int coarseRegistration(const PointCloud<PointXYZ>::Ptr& cloud,
	const PointCloud<PointXYZ>::Ptr& cloud_reference,
	const int& k,
	const float& curvature_threshold,
	const float& keypoint_resolution,
	const int& max_iteration_num,
	const float& dis_err_tolerance,
	MatrixXd& R, VectorXd& T)
{
	R = MatrixXd::Identity(3, 3);
	T = VectorXd::Zero(3);
	if (!cloud || !cloud_reference || cloud->size() < 3 || cloud_reference->size() < 3)
		return 0;

	cout << "Step 1: 预处理-计算法向量" << endl;
	PointCloud<Normal>::Ptr normals(new PointCloud<Normal>());
	PointCloud<Normal>::Ptr normals_reference(new PointCloud<Normal>());
	search::KdTree<PointXYZ>::Ptr tree_src(new search::KdTree<PointXYZ>());
	search::KdTree<PointXYZ>::Ptr tree_ref(new search::KdTree<PointXYZ>());
	NormalEstimation<PointXYZ, Normal> ne;

	tree_src->setInputCloud(cloud);
	ne.setInputCloud(cloud);
	ne.setSearchMethod(tree_src);
	ne.setKSearch(k);
	ne.compute(*normals);

	tree_ref->setInputCloud(cloud_reference);
	ne.setInputCloud(cloud_reference);
	ne.setSearchMethod(tree_ref);
	ne.setKSearch(k);
	ne.compute(*normals_reference);

	cout << "Step 2: 计算待配准点云和参考点云中的关键点" << endl;
	PointCloud<PointXYZ>::Ptr keypoints(new PointCloud<PointXYZ>());
	PointCloud<PointXYZ>::Ptr keypoints_reference(new PointCloud<PointXYZ>());
	estimateKeypoints(cloud, curvature_threshold, keypoint_resolution, normals, keypoints);
	estimateKeypoints(cloud_reference, curvature_threshold, keypoint_resolution, normals_reference, keypoints_reference);
	if (keypoints->size() < 3 || keypoints_reference->size() < 3)
	{
		cerr << "ERROR：关键点个数太少，无法进行配准！" << endl;
		return 0;
	}

	cout << "Step 3: 计算待配准点云和参考点云中的关键点特征" << endl;
	PointCloud<PFHSignature125>::Ptr features(new PointCloud<PFHSignature125>());
	PointCloud<PFHSignature125>::Ptr features_reference(new PointCloud<PFHSignature125>());
	computePFHFeatures(cloud, normals, keypoints, k, features);
	computePFHFeatures(cloud_reference, normals_reference, keypoints_reference, k, features_reference);

	cout << "Step 4: 估算关键点点对之间的对应关系" << endl;
	Correspondences all_correspondence;
	registration::CorrespondenceEstimation<PFHSignature125, PFHSignature125> est;
	est.setInputSource(features);
	est.setInputTarget(features_reference);
	est.determineReciprocalCorrespondences(all_correspondence);

	cout << "共有" << all_correspondence.size() << "对匹配点。" << endl;
	if (all_correspondence.size() < 3)
	{
		cerr << "ERROR：匹配点对少于 3 对，无法求解变换！" << endl;
		return 0;
	}

	cout << "Step 5: 利用RANSAC排除误匹配，并求解最优R和T" << endl;
	PointCloud<PointXYZ>::Ptr resample_cloud(new PointCloud<PointXYZ>());
	VoxelGrid<PointXYZ> voxel;
	voxel.setInputCloud(cloud);
	voxel.setLeafSize(keypoint_resolution, keypoint_resolution, keypoint_resolution);
	voxel.filter(*resample_cloud);
	if (resample_cloud->empty())
		resample_cloud = cloud;

	PointCloud<PointXYZ>::Ptr tmp(new PointCloud<PointXYZ>());
	PointCloud<PointXYZ>::Ptr tmp_reference(new PointCloud<PointXYZ>());
	PointCloud<PointXYZ>::Ptr tmp_aligned(new PointCloud<PointXYZ>());

	std::mt19937 rng(42);
	std::uniform_int_distribution<size_t> dist(0, all_correspondence.size() - 1);
	int max_count = 0;
	for (int i = 0; i < max_iteration_num; i++)
	{
		cout << "-----第" << i + 1 << "次迭代-----" << endl;
		size_t i1 = dist(rng);
		size_t i2 = dist(rng);
		size_t i3 = dist(rng);
		if (i1 == i2 || i1 == i3 || i2 == i3)
			continue;

		tmp->clear();
		tmp_reference->clear();
		tmp->push_back(keypoints->points[all_correspondence[i1].index_query]);
		tmp->push_back(keypoints->points[all_correspondence[i2].index_query]);
		tmp->push_back(keypoints->points[all_correspondence[i3].index_query]);
		tmp_reference->push_back(keypoints_reference->points[all_correspondence[i1].index_match]);
		tmp_reference->push_back(keypoints_reference->points[all_correspondence[i2].index_match]);
		tmp_reference->push_back(keypoints_reference->points[all_correspondence[i3].index_match]);

		MatrixXd tmp_R;
		VectorXd tmp_T;
		if (!solveTransform(tmp, tmp_reference, tmp_R, tmp_T))
			continue;

		transformPointCloud(resample_cloud, tmp_aligned, tmp_R, tmp_T);
		int count = countIdenticalPoints(tmp_aligned, tree_ref, dis_err_tolerance);
		if (count > max_count)
		{
			max_count = count;
			R = tmp_R;
			T = tmp_T;
		}
		cout << "  " << count << "点对满足距离容差条件" << endl;
	}

	if (max_count == 0)
	{
		cerr << "ERROR：粗配准未找到满足距离容差的有效变换！" << endl;
		return 0;
	}
	return 1;
}

int fineRegistrationICP(const PointCloud<PointXYZ>::Ptr& cloud,
	const PointCloud<PointXYZ>::Ptr& cloud_reference,
	MatrixXd& R, VectorXd& T)
{
	R = MatrixXd::Identity(3, 3);
	T = VectorXd::Zero(3);
	if (!cloud || !cloud_reference || cloud->size() < 3 || cloud_reference->empty())
		return 0;

	const int MaxIteration = 100;
	search::KdTree<PointXYZ>::Ptr tree(new search::KdTree<PointXYZ>());
	tree->setInputCloud(cloud_reference);

	PointCloud<PointXYZ>::Ptr cloud_tmp(new PointCloud<PointXYZ>(*cloud));
	const size_t n_pts = cloud->size();
	vector<int> match_idx(n_pts, 0);
	vector<float> distances(n_pts, 0.0f);
	vector<int> nn_indices(1);
	vector<float> nn_distances(1);
	double prev_mean_distance = numeric_limits<double>::infinity();

	for (int iter = 0; iter < MaxIteration; ++iter)
	{
		for (size_t i = 0; i < cloud_tmp->size(); i++)
		{
			tree->nearestKSearch((*cloud_tmp)[i], 1, nn_indices, nn_distances);
			match_idx[i] = nn_indices[0];
			distances[i] = std::sqrt(std::max(0.0f, nn_distances[0]));
		}

		// 剔除距离大于 3 倍中值距离的错误点对
		vector<float> sorted_d = distances;
		size_t mid = sorted_d.size() / 2;
		nth_element(sorted_d.begin(), sorted_d.begin() + mid, sorted_d.end());
		float reject_thresh = std::max(3.0f * sorted_d[mid], 1e-5f);

		PointCloud<PointXYZ>::Ptr pts(new PointCloud<PointXYZ>());
		PointCloud<PointXYZ>::Ptr pts_reference(new PointCloud<PointXYZ>());
		pts->points.reserve(n_pts);
		pts_reference->points.reserve(n_pts);
		for (size_t i = 0; i < n_pts; i++)
		{
			if (distances[i] <= reject_thresh)
			{
				pts->points.push_back((*cloud_tmp)[i]);
				pts_reference->points.push_back((*cloud_reference)[match_idx[i]]);
			}
		}
		pts->width = static_cast<uint32_t>(pts->points.size());
		pts->height = 1;
		pts_reference->width = static_cast<uint32_t>(pts_reference->points.size());
		pts_reference->height = 1;

		if (pts->size() < 3)
			break;

		MatrixXd dR = MatrixXd::Identity(3, 3);
		VectorXd dT = VectorXd::Zero(3);
		if (!solveTransform(pts, pts_reference, dR, dT))
			break;

		// 累积变换作用于原始点云 cloud，更新 cloud_tmp（避免将累积 R 重复连乘在已变换点云上）
		R = dR * R;
		T = dR * T + dT;
		transformPointCloud(cloud, cloud_tmp, R, T);

		double sum_dist = 0.0;
		for (size_t i = 0; i < cloud_tmp->size(); i++)
		{
			tree->nearestKSearch((*cloud_tmp)[i], 1, nn_indices, nn_distances);
			sum_dist += std::sqrt(std::max(0.0f, nn_distances[0]));
		}
		double mean_distance = sum_dist / static_cast<double>(cloud_tmp->size());
		if (mean_distance < 1e-5 || std::abs(prev_mean_distance - mean_distance) < 1e-6)
			break;
		prev_mean_distance = mean_distance;
	}
	return 1;
}

// 用法：PCRegistration.exe [待配准PCD] [参考PCD] [C|F] [输出PCD] [--view]
int main(int argc, char* argv[])
{
	pctools::initConsoleUTF8();

	bool show_view = false;
	bool has_cli = (argc > 1);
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
			cout << "用法: PCRegistration.exe [source.pcd] [target.pcd] [C|F] [output.pcd] [--view]" << endl;
			return 0;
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

	if (has_cli && pos_args.size() != 4)
	{
		cerr << "用法: PCRegistration.exe <source.pcd> <target.pcd> <C|F> <output.pcd> [--view]" << endl;
		return 1;
	}

	string infpath1;
	string infpath2;
	string mode_str;
	string outfpath;
	if (has_cli)
	{
		infpath1 = pos_args[0];
		infpath2 = pos_args[1];
		mode_str = pos_args[2];
		outfpath = pos_args[3];
	}
	else
	{
		if (!pctools::readInteractiveLine("请输入待配准的点云PCD文件路径:", infpath1) ||
			!pctools::readInteractiveLine("请输入作为参考的点云PCD文件路径:", infpath2))
		{
			cerr << "错误: 点云文件路径为空。" << endl;
			return 1;
		}
	}

	PointCloud<PointXYZ>::Ptr cloud(new PointCloud<PointXYZ>());
	if (io::loadPCDFile<PointXYZ>(infpath1, *cloud) == -1 || cloud->empty())
	{
		PCL_ERROR("无法读取文件或点云为空: %s\n", infpath1.c_str());
		return 1;
	}
	PointCloud<PointXYZ>::Ptr cloud_reference(new PointCloud<PointXYZ>());
	if (io::loadPCDFile<PointXYZ>(infpath2, *cloud_reference) == -1 || cloud_reference->empty())
	{
		PCL_ERROR("无法读取文件或点云为空: %s\n", infpath2.c_str());
		return 1;
	}

	if (!has_cli)
	{
		if (!pctools::readInteractiveLine("进行点云粗配准，请输入：C， 点云精配准，请输入：F", mode_str))
		{
			cerr << "错误: 未输入配准模式。" << endl;
			return 1;
		}
	}

	string mode_low = pctools::toLowerASCII(mode_str);
	MatrixXd R = MatrixXd::Identity(3, 3);
	VectorXd T = VectorXd::Zero(3);
	int res = 0;
	if (mode_low == "c" || mode_low == "coarse")
	{
		res = coarseRegistration(cloud, cloud_reference, 10, 0.2f, 0.3f, 20, 0.1f, R, T);
	}
	else if (mode_low == "f" || mode_low == "fine" || mode_low == "icp")
	{
		res = fineRegistrationICP(cloud, cloud_reference, R, T);
	}
	else
	{
		cerr << "错误: 无效的配准模式 '" << mode_str << "'（仅支持 C 或 F）。" << endl;
		return 1;
	}

	if (res == 0)
	{
		cerr << "错误: 点云配准失败。" << endl;
		return 1;
	}

	cout << "rotation is: " << endl << R << endl;
	cout << "translation is: " << endl << T << endl;

	PointCloud<PointXYZ>::Ptr cloud_aligned(new PointCloud<PointXYZ>());
	transformPointCloud(cloud, cloud_aligned, R, T);

	if (!has_cli)
	{
		if (!pctools::readInteractiveLine("请输入变换后的点云文件保存路径:", outfpath))
		{
			cerr << "错误: 输出文件路径为空。" << endl;
			return 1;
		}
	}

	if (io::savePCDFile(outfpath, *cloud_aligned) == -1)
	{
		cerr << "错误: 保存变换后点云失败: " << outfpath << endl;
		return 1;
	}

	if (!has_cli)
	{
		if (!pctools::readInteractiveYesNo("是否可视化点云？(是：y，否：n)", show_view))
		{
			cerr << "错误: 无效的可视化选项。" << endl;
			return 1;
		}
	}

	if (show_view)
	{
		boost::shared_ptr<visualization::PCLVisualizer> viewer(new visualization::PCLVisualizer("Cloud Viewer1"));
		viewer->setBackgroundColor(0.5, 1.0, 1.0);
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color1(cloud_reference, 255, 0, 0);
		viewer->addPointCloud(cloud_reference, cloud_color1, "PointCloud1");
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color2(cloud, 0, 255, 0);
		viewer->addPointCloud(cloud, cloud_color2, "PointCloud2");
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color3(cloud_aligned, 0, 0, 255);
		viewer->addPointCloud(cloud_aligned, cloud_color3, "PointCloud3");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud1");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud2");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud3");
		viewer->addCoordinateSystem();
		viewer->spin();
	}
	return 0;
}

#include "RegionGrowing.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>

using namespace std;
using namespace pcl;

RegionGrowing::RegionGrowing(
	const PointCloud<PointXYZ>::Ptr& pc,
	const Params& pa)
{
	para = pa;
	cloud.reset(new PointCloud<PointXYZ>);
	copyPointCloud(*pc, *cloud);
	normals = NULL;
	tree = NULL;
}

int RegionGrowing::doRegionGrowing(vector<vector<int>>& clusters, vector<int>& unclustered)
{
	clusters.clear();
	unclustered.clear();
	if (!cloud || cloud->empty())
		return 0;

	// Step 1: 创建 kdtree，完成法向量和曲率的计算
	cout << "Creating KD tree..." << endl;
	if (tree == NULL)
		tree.reset(new search::KdTree<PointXYZ>);
	tree->setInputCloud(cloud);

	cout << "Estimating normals and curvatures..." << endl;
	if (normals == NULL)
		normals.reset(new PointCloud<Normal>);
	NormalEstimation<PointXYZ, Normal> normal_estimator;
	normal_estimator.setInputCloud(cloud);
	normal_estimator.setSearchMethod(tree);
	normal_estimator.setKSearch(para.k);
	normal_estimator.compute(*normals);

	// Step 2: 生长前准备
	cout << "Determining the neighbourhood of each point..." << endl;
	int pts_num = static_cast<int>(cloud->points.size());
	vector<vector<int>> point_neighbourhood(pts_num);
	for (int i = 0; i < pts_num; i++)
	{
		vector<int> nb_indices;
		vector<float> nb_distances;
		tree->nearestKSearch(cloud->points[i], para.neighbour_num, nb_indices, nb_distances);
		point_neighbourhood[i] = std::move(nb_indices);
	}

	vector<bool> point_flags(pts_num, false);
	vector<int> sorted_curvature_indices = sortCurvatures();

	// Step 3: 进行区域生长
	cout << "Region growing..." << endl;
	float cos_theta_threshold = std::cos(para.theta_threshold);
	int assigned_count = 0;

	for (int start_idx : sorted_curvature_indices)
	{
		if (point_flags[start_idx])
			continue;

		clock_t time0 = clock();
		vector<int> inliers;
		queue<int> seeds;
		point_flags[start_idx] = true;
		seeds.push(start_idx);

		while (!seeds.empty())
		{
			int seed_idx = seeds.front();
			seeds.pop();
			inliers.push_back(seed_idx);

			Eigen::Map<Eigen::Vector3f> seed_p_normal(static_cast<float*>((*normals)[seed_idx].normal));
			if (!seed_p_normal.allFinite())
				continue;

			const vector<int>& seed_neighbours = point_neighbourhood[seed_idx];
			for (size_t i = 0; i < seed_neighbours.size(); i++)
			{
				int nb_p_idx = seed_neighbours[i];
				if (point_flags[nb_p_idx])
					continue;

				Eigen::Map<Eigen::Vector3f> nb_p_normal(static_cast<float*>((*normals)[nb_p_idx].normal));
				if (!nb_p_normal.allFinite())
					continue;

				float dot_product = std::abs(nb_p_normal.dot(seed_p_normal));
				if (dot_product > cos_theta_threshold)
				{
					point_flags[nb_p_idx] = true;
					if ((*normals)[nb_p_idx].curvature < para.curvature_threshold)
						seeds.push(nb_p_idx);
					else
						inliers.push_back(nb_p_idx);
				}
			}
		}

		assigned_count += static_cast<int>(inliers.size());
		if (static_cast<int>(inliers.size()) > para.min_segment_size)
		{
			clusters.push_back(std::move(inliers));
			clock_t time1 = clock();
			cout << " --> New Cluster: " << clusters.size() << " is generated, Taking time: "
				<< (time1 - time0) / 1000.0 << "s. And "
				<< (pts_num - assigned_count) << " points remaining." << endl;
		}
		else
		{
			unclustered.insert(unclustered.end(), inliers.begin(), inliers.end());
		}
	}

	cout << "Totally " << unclustered.size() << " points are unclustered." << endl;
	return 1;
}

vector<int> RegionGrowing::sortCurvatures()
{
	vector<float> v;
	v.reserve(normals->points.size());
	for (size_t i = 0; i < normals->points.size(); i++)
	{
		float c = (*normals)[i].curvature;
		v.push_back(std::isfinite(c) ? c : 1e9f);
	}
	vector<int> idx(v.size());
	iota(idx.begin(), idx.end(), 0);
	sort(idx.begin(), idx.end(),
		[&v](int i1, int i2) { return v[i1] < v[i2]; });
	return idx;
}

RegionGrowing::~RegionGrowing()
{
	if (cloud)
	{
		cloud->resize(0);
	}
	if (normals)
	{
		normals->resize(0);
	}
}

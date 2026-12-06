#include "RANSACPlane.h"
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

using namespace std;
using namespace pcl;
using namespace Eigen;

RANSACPlane::RANSACPlane(const PointCloud<PointXYZ>::Ptr& pc, const RANSACParams& pa)
{
	param = pa;
	cloud.reset(new PointCloud<PointXYZ>);
	copyPointCloud(*pc, *cloud);
}

RANSACPlane::~RANSACPlane()
{
	if (cloud)
		cloud->resize(0);
}

// 解算平面系数：pt_indices 为 cloud 中 3 个点的索引号；不共线时写出归一化平面系数并返回 true
bool RANSACPlane::computePlaneCoefficients(int* pt_indices, Vector4f& coefficient)
{
	if (!cloud || pt_indices[0] == pt_indices[1] || pt_indices[1] == pt_indices[2] || pt_indices[2] == pt_indices[0])
		return false;

	const int n = static_cast<int>(cloud->size());
	if (pt_indices[0] < 0 || pt_indices[0] >= n ||
		pt_indices[1] < 0 || pt_indices[1] >= n ||
		pt_indices[2] < 0 || pt_indices[2] >= n)
		return false;

	Vector3f p0 = (*cloud)[pt_indices[0]].getVector3fMap();
	Vector3f p1 = (*cloud)[pt_indices[1]].getVector3fMap();
	Vector3f p2 = (*cloud)[pt_indices[2]].getVector3fMap();

	// 使用叉积模长判定三点共线，避免水平面/坐标轴对齐平面出现 0/0 = NaN
	Vector3f v1 = p1 - p0;
	Vector3f v2 = p2 - p0;
	Vector3f normal = v1.cross(v2);
	float norm = normal.norm();
	if (!std::isfinite(norm) || norm < 1e-12f)
		return false;

	normal /= norm;
	coefficient[0] = normal[0];
	coefficient[1] = normal[1];
	coefficient[2] = normal[2];
	coefficient[3] = -normal.dot(p0);
	return true;
}

void RANSACPlane::findUnclusteredPointsWithinDistance(const Vector4f& coefficient,
	const vector<int>& unclustered, vector<int>& inliers, float& distance)
{
	inliers.clear();
	distance = 0.0f;
	for (size_t i = 0; i < unclustered.size(); i++)
	{
		const PointXYZ& p = (*cloud)[unclustered[i]];
		Vector4f pt(p.x, p.y, p.z, 1.0f);
		float d = std::abs(coefficient.dot(pt));

		if (d < param.distance_threshold)
		{
			inliers.push_back(unclustered[i]);
			distance += d;
		}
	}
}

int RANSACPlane::segment(vector<vector<int>>& clusters, vector<int>& unclustered)
{
	clusters.clear();
	unclustered.clear();
	if (!cloud || cloud->empty())
		return 0;

	int pts_num = static_cast<int>(cloud->size());
	unclustered.resize(pts_num);
	iota(unclustered.begin(), unclustered.end(), 0);

	std::mt19937 rng(42);
	vector<int> inliers;
	vector<int> inliers_temp;

	while (unclustered.size() >= 3 && static_cast<int>(unclustered.size()) > param.min_pts)
	{
		inliers.clear();
		std::uniform_int_distribution<size_t> dist(0, unclustered.size() - 1);

		for (int itr_num = 0; itr_num < param.max_iteration_num; itr_num++)
		{
			size_t u0 = dist(rng);
			size_t u1 = dist(rng);
			size_t u2 = dist(rng);
			if (u0 == u1 || u1 == u2 || u0 == u2)
				continue;

			int pt_indices[3] = {
				unclustered[u0],
				unclustered[u1],
				unclustered[u2]
			};

			Vector4f coefficient;
			if (computePlaneCoefficients(pt_indices, coefficient))
			{
				float distance = 0.0f;
				findUnclusteredPointsWithinDistance(coefficient, unclustered, inliers_temp, distance);
				if (inliers_temp.size() > inliers.size())
				{
					inliers = inliers_temp;
				}
			}
		}

		if (static_cast<int>(inliers.size()) > param.min_pts)
		{
			clusters.push_back(inliers);
			cout << "clustered + 1 (" << inliers.size() << " pts)" << endl;

			vector<char> is_inlier(pts_num, 0);
			for (int idx : inliers)
				is_inlier[idx] = 1;

			vector<int> remaining;
			remaining.reserve(unclustered.size() - inliers.size());
			for (int idx : unclustered)
			{
				if (!is_inlier[idx])
					remaining.push_back(idx);
			}
			unclustered.swap(remaining);
		}
		else
		{
			// 剩余未分类点中已无法拟合出超过 min_pts 的平面，正常结束迭代
			break;
		}
	}
	return 1;
}

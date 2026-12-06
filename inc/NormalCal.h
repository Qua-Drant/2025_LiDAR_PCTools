#pragma once

#include <algorithm>
#include <cmath>
#include <vector>
#include <pcl/common/centroid.h>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

using namespace pcl;
using namespace std;
using namespace Eigen;

// 基于最小二乘的法向量计算（局部质心中心化 + 主轴自适应最小二乘平面拟合，避免过原点或垂直平面奇异 NaN）
inline void IsNormal(const PointCloud<PointXYZ>::Ptr& cloud,
	const int& k_neighbors,
	PointCloud<Normal>::Ptr& normals)
{
	if (normals == NULL)
		normals = PointCloud<Normal>::Ptr(new PointCloud<Normal>);
	normals->clear();
	if (!cloud || cloud->empty() || k_neighbors < 3)
		return;

	KdTreeFLANN<PointXYZ>::Ptr kdtree(new KdTreeFLANN<PointXYZ>);
	kdtree->setInputCloud(cloud);

	for (const auto& point : *cloud)
	{
		vector<int> KNNIndices;
		vector<float> KNNSquaredDistances;
		int found = kdtree->nearestKSearch(point, k_neighbors, KNNIndices, KNNSquaredDistances);
		if (found >= 3)
		{
			Vector3d centroid = Vector3d::Zero();
			for (int i = 0; i < found; i++)
			{
				const auto& pt = cloud->points[KNNIndices[i]];
				centroid += Vector3d(pt.x, pt.y, pt.z);
			}
			centroid /= static_cast<double>(found);

			MatrixXd Q(found, 3);
			Vector3d var = Vector3d::Zero();
			for (int i = 0; i < found; i++)
			{
				const auto& pt = cloud->points[KNNIndices[i]];
				Vector3d d = Vector3d(pt.x, pt.y, pt.z) - centroid;
				Q.row(i) = d.transpose();
				var += d.cwiseProduct(d);
			}

			// 选取方差最小的坐标轴 m 作为因变量轴，保证法向量在该轴分量非零，方程组良态
			int m = 0;
			if (var(1) < var(m)) m = 1;
			if (var(2) < var(m)) m = 2;
			int u = (m + 1) % 3;
			int v = (m + 2) % 3;

			MatrixXd A(found, 2);
			VectorXd b(found);
			for (int i = 0; i < found; i++)
			{
				A(i, 0) = Q(i, u);
				A(i, 1) = Q(i, v);
				b(i) = -Q(i, m);
			}

			Matrix2d AtA = A.transpose() * A;
			Vector3d n_vec = Vector3d::Zero();
			if (std::abs(AtA.determinant()) > 1e-18)
			{
				Vector2d sol = AtA.ldlt().solve(A.transpose() * b);
				n_vec(u) = sol(0);
				n_vec(v) = sol(1);
				n_vec(m) = 1.0;
			}
			else
			{
				JacobiSVD<MatrixXd> svd(Q, ComputeThinV);
				n_vec = svd.matrixV().col(2);
			}

			double norm_xyz = n_vec.norm();
			if (std::isfinite(norm_xyz) && norm_xyz > 1e-12)
			{
				n_vec /= norm_xyz;
				normals->push_back(Normal(
					static_cast<float>(n_vec(0)),
					static_cast<float>(n_vec(1)),
					static_cast<float>(n_vec(2))));
			}
			else
			{
				normals->push_back(Normal(0.0f, 0.0f, 0.0f));
			}
		}
		else
		{
			normals->push_back(Normal(0.0f, 0.0f, 0.0f));
		}
	}
}

// 基于 PCA 的法向量计算
inline void pcaNormal(const PointCloud<PointXYZ>::Ptr& cloud,
	const int& k_neighbors,
	PointCloud<Normal>::Ptr& normals)
{
	if (normals == NULL)
		normals = PointCloud<Normal>::Ptr(new PointCloud<Normal>);
	normals->clear();
	if (!cloud || cloud->empty() || k_neighbors < 3)
		return;

	KdTreeFLANN<PointXYZ>::Ptr kdtree(new KdTreeFLANN<PointXYZ>);
	kdtree->setInputCloud(cloud);

	for (const auto& point : *cloud)
	{
		vector<int> KNNIndices;
		vector<float> KNNSquaredDistances;
		int found = kdtree->nearestKSearch(point, k_neighbors, KNNIndices, KNNSquaredDistances);
		if (found >= 3)
		{
			PointCloud<PointXYZ>::Ptr nb_cloud(new PointCloud<PointXYZ>);
			copyPointCloud(*cloud, KNNIndices, *nb_cloud);

			Vector4f centroid;
			Matrix3f covariance;
			compute3DCentroid(*nb_cloud, centroid);
			computeCovarianceMatrix(*nb_cloud, centroid, covariance);

			SelfAdjointEigenSolver<Matrix3f> eigen_solver(covariance, ComputeEigenvectors);
			Matrix3f eigenVectors = eigen_solver.eigenvectors(); // 每一列对应一个特征向量
			Vector3f eigenValues = eigen_solver.eigenvalues();   // 按从小到大排列

			// 最小特征值对应第 0 列特征向量（而非第 0 行）
			Vector3f n_vec = eigenVectors.col(0);
			float norm_xyz = n_vec.norm();
			if (std::isfinite(norm_xyz) && norm_xyz > 1e-12f)
			{
				n_vec /= norm_xyz;
				float l0 = std::max(0.0f, eigenValues(0));
				float l1 = std::max(0.0f, eigenValues(1));
				float l2 = std::max(0.0f, eigenValues(2));
				float sum = l0 + l1 + l2;
				Normal n_out(n_vec(0), n_vec(1), n_vec(2));
				n_out.curvature = (sum > 1e-12f) ? (l0 / sum) : 0.0f;
				normals->push_back(n_out);
			}
			else
			{
				normals->push_back(Normal(0.0f, 0.0f, 0.0f));
			}
		}
		else
		{
			normals->push_back(Normal(0.0f, 0.0f, 0.0f));
		}
	}
}

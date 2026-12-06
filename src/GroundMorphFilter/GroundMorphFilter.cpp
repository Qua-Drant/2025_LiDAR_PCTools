#include "../common/cli_utils.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <pcl/common/common.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>
#include "morthFilter.h"

using namespace std;
using namespace pcl;

namespace {

bool saveCloudPCD(const string& path, const PointCloud<PointXYZ>& cloud)
{
	if (cloud.empty())
	{
		ofstream ofs(path, ios::binary);
		if (!ofs.is_open())
			return false;
		ofs << "# .PCD v0.7 - Point Cloud Data file format\n"
			<< "VERSION 0.7\n"
			<< "FIELDS x y z\n"
			<< "SIZE 4 4 4\n"
			<< "TYPE F F F\n"
			<< "COUNT 1 1 1\n"
			<< "WIDTH 0\n"
			<< "HEIGHT 1\n"
			<< "VIEWPOINT 0 0 0 1 0 0 0\n"
			<< "POINTS 0\n"
			<< "DATA ascii\n";
		return ofs.good();
	}
	return io::savePCDFile(path, cloud) != -1;
}

}  // namespace

morphFilter::morphFilter(PointCloud<PointXYZ>::Ptr& pc, Params par)
{
	cloud = pc;
	params = par;
	grid_data = NULL;
	rows = 0;
	cols = 0;
}

morphFilter::~morphFilter()
{
	if (cloud)
		cloud->resize(0);
	delete[] grid_data;
}

int morphFilter::Rasterization()
{
	if (cloud == NULL || cloud->empty() || params.resolution <= 0.0f)
		return 0;

	getMinMax3D(*cloud, min, max);

	rows = int((max.y - min.y) / params.resolution) + 1;
	cols = int((max.x - min.x) / params.resolution) + 1;
	if (rows <= 0 || cols <= 0)
		return 0;
	cout << "The size of the raster: " << rows << " * " << cols << endl;

	if (grid_data != NULL)
		delete[] grid_data;
	grid_data = new float[rows * cols];
	fill_n(grid_data, rows * cols, FLT_MAX);

	for (const auto& p : cloud->points)
	{
		int r = std::max(0, std::min(int((p.y - min.y) / params.resolution), rows - 1));
		int c = std::max(0, std::min(int((p.x - min.x) / params.resolution), cols - 1));
		float v = grid_data[r * cols + c];
		grid_data[r * cols + c] = p.z < v ? p.z : v;
	}

	// 基于填洞前的原始栅格快照填补空洞，避免级联偏移
	float* grid_snapshot = new float[rows * cols];
	memcpy(grid_snapshot, grid_data, sizeof(float) * rows * cols);
	for (int r = 0; r < rows; r++)
	{
		for (int c = 0; c < cols; c++)
		{
			if (grid_snapshot[r * cols + c] == FLT_MAX)
				grid_data[r * cols + c] = fillHole(r, c, grid_snapshot);
		}
	}
	delete[] grid_snapshot;

	cout << "Rasterization finished!" << endl;
	return 1;
}

float morphFilter::fillHole(const int& row, const int& col, float* grid)
{
	const int max_level = std::max(rows, cols);
	for (int level = 1; level <= max_level; ++level)
	{
		float best = FLT_MAX;
		int r_top = row - level;
		int r_bot = row + level;
		int c_left = col - level;
		int c_right = col + level;

		for (int c = c_left; c <= c_right; ++c)
		{
			if (c >= 0 && c < cols)
			{
				if (r_top >= 0 && r_top < rows && grid[r_top * cols + c] < best)
					best = grid[r_top * cols + c];
				if (r_bot >= 0 && r_bot < rows && grid[r_bot * cols + c] < best)
					best = grid[r_bot * cols + c];
			}
		}
		for (int r = r_top + 1; r <= r_bot - 1; ++r)
		{
			if (r >= 0 && r < rows)
			{
				if (c_left >= 0 && c_left < cols && grid[r * cols + c_left] < best)
					best = grid[r * cols + c_left];
				if (c_right >= 0 && c_right < cols && grid[r * cols + c_right] < best)
					best = grid[r * cols + c_right];
			}
		}
		if (best < FLT_MAX)
			return best;
	}
	return 0.0f;
}

int morphFilter::open(int win_size, float* grid)
{
	erosion(win_size, grid);
	dilation(win_size, grid);
	return 1;
}

void morphFilter::erosion(int win_size, float* grid)
{
	float* grid_tmp = new float[rows * cols];
	memcpy(grid_tmp, grid, sizeof(float) * rows * cols);

	for (int row = 0; row < rows; row++)
	{
		for (int col = 0; col < cols; col++)
		{
			float v = grid_tmp[row * cols + col];
			for (int r = row - win_size; r <= row + win_size; r++)
			{
				for (int c = col - win_size; c <= col + win_size; c++)
				{
					if (r >= 0 && r < rows && c >= 0 && c < cols)
					{
						float v_tmp = grid_tmp[r * cols + c];
						if (v_tmp < v)
							v = v_tmp;
					}
				}
			}
			grid[row * cols + col] = v;
		}
	}

	delete[] grid_tmp;
}

void morphFilter::dilation(int win_size, float* grid)
{
	float* grid_tmp = new float[rows * cols];
	memcpy(grid_tmp, grid, sizeof(float) * rows * cols);

	for (int row = 0; row < rows; row++)
	{
		for (int col = 0; col < cols; col++)
		{
			float v = grid_tmp[row * cols + col];
			for (int r = row - win_size; r <= row + win_size; r++)
			{
				for (int c = col - win_size; c <= col + win_size; c++)
				{
					if (r >= 0 && r < rows && c >= 0 && c < cols)
					{
						float v_tmp = grid_tmp[r * cols + c];
						if (v_tmp > v)
							v = v_tmp;
					}
				}
			}
			grid[row * cols + col] = v;
		}
	}

	delete[] grid_tmp;
}

int morphFilter::seperatePoints(vector<int>& ground_indices, vector<int>& nonground_indices)
{
	float* grid_slope = new float[rows * cols];
	fill_n(grid_slope, rows * cols, 1.0f);

	for (int row = 1; row < rows - 1; row++)
	{
		for (int col = 1; col < cols - 1; col++)
		{
			float a = grid_data[(row - 1) * cols + (col - 1)];
			float b = grid_data[row * cols + (col - 1)];
			float c = grid_data[(row + 1) * cols + (col - 1)];
			float d = grid_data[(row - 1) * cols + col];
			float f = grid_data[(row + 1) * cols + col];
			float g = grid_data[(row - 1) * cols + (col + 1)];
			float h = grid_data[row * cols + (col + 1)];
			float i = grid_data[(row + 1) * cols + (col + 1)];

			double dz_dx = (c + 2 * f + i - a - 2 * d - g) / (8 * params.resolution);
			double dz_dy = (g + 2 * h + i - a - 2 * b - c) / (8 * params.resolution);

			grid_slope[row * cols + col] = static_cast<float>(atan(sqrt(dz_dx * dz_dx + dz_dy * dz_dy)));
		}
	}

	ground_indices.clear();
	nonground_indices.clear();
	for (int idx = 0; idx < static_cast<int>(cloud->size()); idx++)
	{
		int row = std::max(0, std::min(int((cloud->points[idx].y - min.y) / params.resolution), rows - 1));
		int col = std::max(0, std::min(int((cloud->points[idx].x - min.x) / params.resolution), cols - 1));

		float dz = std::abs(cloud->points[idx].z - grid_data[row * cols + col]);
		float elevationThreshold = params.elevationTh + grid_slope[row * cols + col] * params.scalingFactor;

		if (dz <= elevationThreshold)
			ground_indices.push_back(idx);
		else
			nonground_indices.push_back(idx);
	}

	delete[] grid_slope;
	return 1;
}

int morphFilter::doFiltering(vector<int>& ground_indices, vector<int>& nonground_indices)
{
	if (!Rasterization())
		return 0;

	float* grid_tmp = new float[rows * cols];
	for (int win_size = 1; win_size < params.windowMax; win_size++)
	{
		clock_t time0 = clock();
		cout << "-------------------------------------" << endl;
		cout << "Current size of the morphology window: " << win_size << endl;

		memcpy(grid_tmp, grid_data, sizeof(float) * rows * cols);
		open(win_size, grid_tmp);

		float ele_threshold = params.resolution * win_size * params.slopeTol;
		for (int row = 0; row < rows; row++)
		{
			for (int col = 0; col < cols; col++)
			{
				float elevation_before = grid_data[row * cols + col];
				float elevation_after = grid_tmp[row * cols + col];
				grid_data[row * cols + col] = std::abs(elevation_after - elevation_before) > ele_threshold
					? elevation_after
					: elevation_before;
			}
		}

		clock_t time1 = clock();
		cout << "Iteration " << win_size << " takes time: " << (time1 - time0) / 1000.0 << "s" << endl << endl;
	}

	delete[] grid_tmp;
	seperatePoints(ground_indices, nonground_indices);
	return 1;
}

// 用法：GroundMorphFilter.exe [输入PCD] [地面输出PCD] [非地面输出PCD] [resolution] [windowMax] [slopeTol] [elevationTh] [scalingFactor] [--view]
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
			cout << "Usage: GroundMorphFilter.exe [input.pcd] [ground.pcd] [nonground.pcd] "
				 << "[resolution=2.0] [windowMax=15] [slopeTol=0.3] [elevationTh=0.5] [scalingFactor=1.05] [--view]" << endl;
			return 0;
		}
		else if (!arg.empty() && arg[0] == '-')
		{
			cerr << "Unknown option: " << arg << endl;
			return 1;
		}
		else
		{
			pos_args.push_back(arg);
		}
	}

	if (has_cli && (pos_args.size() < 3 || pos_args.size() > 8))
	{
		cerr << "Usage: GroundMorphFilter.exe <input.pcd> <ground.pcd> <nonground.pcd> "
			 << "[resolution] [windowMax] [slopeTol] [elevationTh] [scalingFactor] [--view]" << endl;
		return 1;
	}

	Params par;
	par.resolution = 2.0f;
	par.windowMax = 15;
	par.slopeTol = 0.3f;
	par.elevationTh = 0.5f;
	par.scalingFactor = 1.05f;

	string infpath;
	string outfpath1;
	string outfpath2;
	if (has_cli)
	{
		infpath = pos_args[0];
		outfpath1 = pos_args[1];
		outfpath2 = pos_args[2];
		if (pos_args.size() >= 4 && (!pctools::parseNumber(pos_args[3], par.resolution) || par.resolution <= 0.0f))
		{
			cerr << "Invalid resolution: " << pos_args[3] << endl;
			return 1;
		}
		if (pos_args.size() >= 5 && (!pctools::parseNumber(pos_args[4], par.windowMax) || par.windowMax < 1))
		{
			cerr << "Invalid windowMax: " << pos_args[4] << endl;
			return 1;
		}
		if (pos_args.size() >= 6 && (!pctools::parseNumber(pos_args[5], par.slopeTol) || par.slopeTol < 0.0f))
		{
			cerr << "Invalid slopeTol: " << pos_args[5] << endl;
			return 1;
		}
		if (pos_args.size() >= 7 && (!pctools::parseNumber(pos_args[6], par.elevationTh) || par.elevationTh < 0.0f))
		{
			cerr << "Invalid elevationTh: " << pos_args[6] << endl;
			return 1;
		}
		if (pos_args.size() >= 8 && (!pctools::parseNumber(pos_args[7], par.scalingFactor) || par.scalingFactor < 0.0f))
		{
			cerr << "Invalid scalingFactor: " << pos_args[7] << endl;
			return 1;
		}
	}
	else
	{
		if (!pctools::readInteractiveLine("Please input the path of the PCD file:", infpath))
		{
			cerr << "Error: empty input PCD path." << endl;
			return 1;
		}
	}

	PointCloud<PointXYZ>::Ptr cloud(new PointCloud<PointXYZ>());
	if (io::loadPCDFile<PointXYZ>(infpath, *cloud) == -1 || cloud->empty())
	{
		PCL_ERROR("Failed to load the PCD file or point cloud is empty!\n");
		return 1;
	}

	PointCloud<PointXYZ>::Ptr cloud_backup(new PointCloud<PointXYZ>(*cloud));
	vector<int> ground_indices, nonground_indices;
	morphFilter filter(cloud, par);
	if (!filter.doFiltering(ground_indices, nonground_indices))
	{
		cerr << "Error: morphological filtering failed." << endl;
		return 1;
	}

	PointCloud<PointXYZ>::Ptr ground_cloud(new PointCloud<PointXYZ>());
	PointCloud<PointXYZ>::Ptr nonground_cloud(new PointCloud<PointXYZ>());
	copyPointCloud(*cloud_backup, ground_indices, *ground_cloud);
	copyPointCloud(*cloud_backup, nonground_indices, *nonground_cloud);

	if (!has_cli)
	{
		if (!pctools::readInteractiveLine("Please input the path to save the ground points as PCD files:", outfpath1) ||
			!pctools::readInteractiveLine("Please input the path to save the non-ground points as PCD files:", outfpath2))
		{
			cerr << "Error: empty output PCD path." << endl;
			return 1;
		}
	}

	if (!saveCloudPCD(outfpath1, *ground_cloud) || !saveCloudPCD(outfpath2, *nonground_cloud))
	{
		cerr << "Error: failed to save ground/non-ground PCD files." << endl;
		return 1;
	}

	if (!has_cli)
	{
		if (!pctools::readInteractiveYesNo("Visualization? y(yes) or n(no):", show_view))
		{
			cerr << "Error: invalid visualization option." << endl;
			return 1;
		}
	}

	if (show_view)
	{
		boost::shared_ptr<visualization::PCLVisualizer> viewer(new visualization::PCLVisualizer("Cloud Viewer"));
		viewer->setBackgroundColor(0.5, 1.0, 1.0);
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color1(ground_cloud, 0, 0, 255);
		viewer->addPointCloud(ground_cloud, cloud_color1, "PointCloud1");
		visualization::PointCloudColorHandlerCustom<PointXYZ> cloud_color2(nonground_cloud, 255, 0, 0);
		viewer->addPointCloud(nonground_cloud, cloud_color2, "PointCloud2");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud1");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "PointCloud2");
		viewer->addCoordinateSystem();
		viewer->spin();
	}

	cout << "The filtering is finished!" << endl;
	return 0;
}

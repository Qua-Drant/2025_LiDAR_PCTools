#include "../common/cli_utils.h"

#include <iostream>
#include <numeric>
#include <string>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

#include "RANSACPlane.h"
#include "RegionGrowing.h"

using namespace std;
using namespace pcl;

// 用法：Segmentation.exe [输入PCD] [rg|rp] [输出PCD] [--view]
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
			cout << "Usage: Segmentation.exe [input.pcd] [rg|rp] [output.pcd] [--view]" << endl;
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

	if (has_cli && pos_args.size() != 3)
	{
		cerr << "Usage: Segmentation.exe <input.pcd> <rg|rp> <output.pcd> [--view]" << endl;
		return 1;
	}

	string infpath;
	string method;
	string outpath;
	if (has_cli)
	{
		infpath = pos_args[0];
		method = pctools::toLowerASCII(pos_args[1]);
		outpath = pos_args[2];
	}
	else
	{
		if (!pctools::readInteractiveLine("Please input the path of the PCD file:", infpath))
		{
			cerr << "Error: empty input PCD path." << endl;
			return 1;
		}
	}

	PointCloud<PointXYZ>::Ptr cloud(new PointCloud<PointXYZ>);
	if (io::loadPCDFile<PointXYZ>(infpath, *cloud) == -1 || cloud->empty())
	{
		PCL_ERROR("Failed to load PCD file or point cloud is empty.\n");
		return 1;
	}

	if (!has_cli)
	{
		if (!pctools::readInteractiveLine("Choose the segmentation method: RegionGrowing(rg) / RANSAC(rp)", method))
		{
			cerr << "Error: empty segmentation method." << endl;
			return 1;
		}
		method = pctools::toLowerASCII(method);
	}

	vector<vector<int>> clusters;
	vector<int> unclustered;

	if (method == "rg")
	{
		Params par;
		par.k = 20;
		par.neighbour_num = 20;
		par.min_segment_size = 30;
		par.theta_threshold = static_cast<float>(15.0 / 180.0 * M_PI);
		par.curvature_threshold = 0.7f;
		RegionGrowing rg(cloud, par);
		if (!rg.doRegionGrowing(clusters, unclustered))
		{
			cerr << "Error: RegionGrowing segmentation failed." << endl;
			return 1;
		}
	}
	else if (method == "rp")
	{
		RANSACParams par;
		par.distance_threshold = 0.05f;
		par.error_threshold = 0.01f;
		par.max_iteration_num = 500;
		par.min_pts = 50;
		RANSACPlane rp(cloud, par);
		if (!rp.segment(clusters, unclustered))
		{
			cerr << "Error: RANSAC plane segmentation failed." << endl;
			return 1;
		}
	}
	else
	{
		cerr << "Error: unsupported segmentation method '" << method << "' (expected 'rg' or 'rp')." << endl;
		return 1;
	}

	// 保存分割结果（未归类点保持 label = 0）
	PointCloud<PointXYZL>::Ptr segmented_cloud(new PointCloud<PointXYZL>);
	copyPointCloud(*cloud, *segmented_cloud);
	for (auto& pt : segmented_cloud->points)
	{
		pt.label = 0;
	}
	for (size_t i = 0; i < clusters.size(); i++)
	{
		for (size_t j = 0; j < clusters[i].size(); j++)
		{
			segmented_cloud->points[clusters[i][j]].label = static_cast<uint32_t>(i + 1);
		}
	}

	if (!has_cli)
	{
		if (!pctools::readInteractiveLine("Please input the path to save the segmentation result as PCD file:", outpath))
		{
			cerr << "Error: empty output PCD path." << endl;
			return 1;
		}
	}

	if (io::savePCDFile(outpath, *segmented_cloud) == -1)
	{
		cerr << "Error: failed to save segmented PCD file: " << outpath << endl;
		return 1;
	}
	cout << "Saved " << clusters.size() << " cluster(s) to " << outpath << endl;

	if (!has_cli)
	{
		if (!pctools::readInteractiveYesNo("Visualization? (y/n):", show_view))
		{
			cerr << "Error: invalid visualization option." << endl;
			return 1;
		}
	}

	if (show_view)
	{
		PointCloud<PointXYZRGB>::Ptr colored_cloud(new PointCloud<PointXYZRGB>());
		copyPointCloud(*cloud, *colored_cloud);
		for (size_t i = 0; i < clusters.size(); i++)
		{
			uint8_t r = static_cast<uint8_t>((i * 97 + 73) % 200 + 55);
			uint8_t g = static_cast<uint8_t>((i * 151 + 41) % 200 + 55);
			uint8_t b = static_cast<uint8_t>((i * 53 + 131) % 200 + 55);
			for (size_t j = 0; j < clusters[i].size(); j++)
			{
				colored_cloud->points[clusters[i][j]].r = r;
				colored_cloud->points[clusters[i][j]].g = g;
				colored_cloud->points[clusters[i][j]].b = b;
			}
		}
		for (size_t i = 0; i < unclustered.size(); i++)
		{
			colored_cloud->points[unclustered[i]].r = 0;
			colored_cloud->points[unclustered[i]].g = 0;
			colored_cloud->points[unclustered[i]].b = 0;
		}

		boost::shared_ptr<pcl::visualization::PCLVisualizer> viewer(new pcl::visualization::PCLVisualizer("Cloud Viewer1"));
		viewer->setBackgroundColor(0.5, 1.0, 1.0);
		viewer->addPointCloud(colored_cloud, "point cloud");
		viewer->setPointCloudRenderingProperties(visualization::PCL_VISUALIZER_POINT_SIZE, 2, "point cloud");
		viewer->addCoordinateSystem();
		viewer->spin();
	}
	return 0;
}

#include "../common/cli_utils.h"

#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <las/lasreader.hpp>
#include <las/laswriter.hpp>
#include <las/laszip_decompress_selective_v3.hpp>

using namespace std;
using namespace pcl;

// 将 LAS 点云转换为带有强度的二进制 PCD 文件
int las2pcd_XYZI(const string& las_file_path, const string& pcd_file_path)
{
    cout << "Loading LAS file..." << endl;
    LASreadOpener las_opener;
    las_opener.set_file_name(las_file_path.c_str());
    las_opener.set_decompress_selective(true);

    if (!las_opener.active())
    {
        cerr << "Error: no LAS input specified." << endl;
        return -1;
    }

    PointCloud<PointXYZI>::Ptr cloud(new PointCloud<PointXYZI>);
    bool opened_any = false;

    while (las_opener.active())
    {
        LASreader* las_reader = las_opener.open();
        if (las_reader == 0)
        {
            cerr << "Error: Failed to load the LAS file: " << las_file_path << endl;
            return -1;
        }
        opened_any = true;

        double offset_x = las_reader->header.x_offset;
        double offset_y = las_reader->header.y_offset;
        double offset_z = las_reader->header.z_offset;

        cloud->clear();
        cloud->height = 1;
        cloud->is_dense = false;

        while (las_reader->read_point())
        {
            PointXYZI p;
            p.x = static_cast<float>(las_reader->point.get_x() - offset_x);
            p.y = static_cast<float>(las_reader->point.get_y() - offset_y);
            p.z = static_cast<float>(las_reader->point.get_z() - offset_z);
            p.intensity = static_cast<float>(las_reader->point.get_intensity());
            cloud->push_back(p);
        }

        las_reader->close();
        delete las_reader;
    }

    if (!opened_any || cloud->empty())
    {
        cerr << "Error: LAS file contains no points: " << las_file_path << endl;
        return -1;
    }
    cout << "Loading LAS file finished! Points: " << cloud->size() << endl;

    if (io::savePCDFileBinary<PointXYZI>(pcd_file_path, *cloud) == -1)
    {
        PCL_ERROR("Error saving PCD file.\n");
        return -1;
    }
    cout << "Saving PCD file finished!" << endl;
    return 1;
}

// 将带有 RGB 的 PCD 点云另写为 TXT 文件
int pcd2txt_RGB(const string& pcd_file_path, const string& txt_file_path)
{
    PointCloud<PointXYZRGB>::Ptr cloud(new PointCloud<PointXYZRGB>);
    if (io::loadPCDFile(pcd_file_path, *cloud) == -1 || cloud->empty())
    {
        PCL_ERROR("Error loading PCD file or cloud is empty.\n");
        return -1;
    }

    ofstream of(txt_file_path);
    if (!of.is_open())
    {
        cerr << "Error opening txt file: " << txt_file_path << endl;
        return -1;
    }

    for (size_t i = 0; i < cloud->size(); i++)
    {
        const PointXYZRGB& point = cloud->points[i];
        of << point.x << "\t" << point.y << "\t" << point.z << "\t"
           << static_cast<int>(point.r) << "\t" << static_cast<int>(point.g) << "\t" << static_cast<int>(point.b) << "\n";
    }
    if (!of.good())
        return -1;
    cout << "Saving succeeded!" << endl;
    return 1;
}

// 将带有强度的 PCD 点云另写为 TXT 文件
int pcd2txt_intensity(const string& pcd_file_path, const string& txt_file_path)
{
    PointCloud<PointXYZI>::Ptr cloud(new PointCloud<PointXYZI>);
    if (pcl::io::loadPCDFile(pcd_file_path, *cloud) == -1 || cloud->empty())
    {
        PCL_ERROR("Error loading PCD file or cloud is empty.\n");
        return -1;
    }

    ofstream of(txt_file_path);
    if (!of.is_open())
    {
        cerr << "Error opening txt file: " << txt_file_path << endl;
        return -1;
    }

    for (size_t i = 0; i < cloud->size(); i++)
    {
        const PointXYZI& point = cloud->points[i];
        of << point.x << "\t" << point.y << "\t" << point.z << "\t" << point.intensity << "\n";
    }
    if (!of.good())
        return -1;
    cout << "Saving succeeded!" << endl;
    return 1;
}

int parseConvertType(const string& token)
{
    string low = pctools::toLowerASCII(token);
    if (low == "1" || low == "rgb")
        return 1;
    if (low == "2" || low == "intensity" || low == "xyzi")
        return 2;
    return 0;
}

int visualizePCD(const string& pcd_file_path, int type)
{
    if (type == 1)
    {
        PointCloud<PointXYZRGB>::Ptr cloud(new PointCloud<PointXYZRGB>);
        if (pcl::io::loadPCDFile(pcd_file_path, *cloud) == -1 || cloud->empty())
        {
            PCL_ERROR("Error loading PCD file.\n");
            return -1;
        }
        pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("Cloud Viewer1"));
        viewer->setBackgroundColor(0.5, 1.0, 1.0);
        viewer->addPointCloud(cloud, "Color point cloud");
        viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "Color point cloud");
        viewer->addCoordinateSystem();
        viewer->spin();
        return 0;
    }

    PointCloud<PointXYZI>::Ptr cloud(new PointCloud<PointXYZI>);
    if (pcl::io::loadPCDFile(pcd_file_path, *cloud) == -1 || cloud->empty())
    {
        PCL_ERROR("Error loading PCD file.\n");
        return -1;
    }

    float max_intensity = -1e9f;
    float min_intensity = 1e9f;
    for (size_t i = 0; i < cloud->size(); i++)
    {
        float inten = cloud->points[i].intensity;
        if (inten > max_intensity) max_intensity = inten;
        if (inten < min_intensity) min_intensity = inten;
    }
    cout << "Max intensity: " << max_intensity << endl;
    cout << "Min intensity: " << min_intensity << endl;

    float denom = (max_intensity > min_intensity) ? (max_intensity - min_intensity) : 1.0f;
    PointCloud<PointXYZRGB>::Ptr cloud_rgb(new PointCloud<PointXYZRGB>);
    copyPointCloud(*cloud, *cloud_rgb);
    for (size_t i = 0; i < cloud_rgb->size(); i++)
    {
        float norm = (cloud->points[i].intensity - min_intensity) / denom;
        cloud_rgb->points[i].r = static_cast<uint8_t>(255.0f * norm);
        cloud_rgb->points[i].g = static_cast<uint8_t>(255.0f * std::abs(2.0f * norm - 1.0f));
        cloud_rgb->points[i].b = static_cast<uint8_t>(255.0f * (1.0f - norm));
    }

    pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("Cloud Viewer2"));
    viewer->setBackgroundColor(0.5, 1.0, 1.0);
    viewer->addPointCloud(cloud_rgb, "Intensity point cloud");
    viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "Intensity point cloud");
    viewer->addCoordinateSystem();
    viewer->spin();
    return 0;
}

// 用法：
//   IOandVisualization.exe las2pcd <input.las> <output.pcd> [--view]
//   IOandVisualization.exe pcd2txt <input.pcd> <output.txt> [rgb|intensity|1|2] [--view]
//   IOandVisualization.exe <input.las> <output.pcd> <output.txt> [rgb|intensity|1|2] [--view]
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
            cout << "Usage:\n"
                 << "  IOandVisualization.exe las2pcd <input.las> <output.pcd> [--view]\n"
                 << "  IOandVisualization.exe pcd2txt <input.pcd> <output.txt> [rgb|intensity] [--view]\n"
                 << "  IOandVisualization.exe <input.las> <output.pcd> <output.txt> [rgb|intensity] [--view]" << endl;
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

    if (has_cli)
    {
        if (pos_args.empty())
        {
            cerr << "Error: missing subcommand or file paths." << endl;
            return 1;
        }
        string sub = pctools::toLowerASCII(pos_args[0]);
        if (sub == "las2pcd")
        {
            if (pos_args.size() != 3 ||
                (!pctools::hasExtensionCI(pos_args[1], ".las") && !pctools::hasExtensionCI(pos_args[1], ".laz")) ||
                !pctools::hasExtensionCI(pos_args[2], ".pcd"))
            {
                cerr << "Usage: IOandVisualization.exe las2pcd <input.las> <output.pcd> [--view]" << endl;
                return 1;
            }
            if (las2pcd_XYZI(pos_args[1], pos_args[2]) < 0)
                return 1;
            if (show_view && visualizePCD(pos_args[2], 2) < 0)
                return 1;
            return 0;
        }
        if (sub == "pcd2txt")
        {
            if ((pos_args.size() != 3 && pos_args.size() != 4) ||
                !pctools::hasExtensionCI(pos_args[1], ".pcd") ||
                !pctools::hasExtensionCI(pos_args[2], ".txt"))
            {
                cerr << "Usage: IOandVisualization.exe pcd2txt <input.pcd> <output.txt> [rgb|intensity] [--view]" << endl;
                return 1;
            }
            int type = (pos_args.size() == 4) ? parseConvertType(pos_args[3]) : 2;
            if (type == 0)
            {
                cerr << "Error: invalid convert type '" << pos_args[3] << "' (expected rgb/1 or intensity/2)." << endl;
                return 1;
            }
            int res = (type == 1) ? pcd2txt_RGB(pos_args[1], pos_args[2]) : pcd2txt_intensity(pos_args[1], pos_args[2]);
            if (res < 0)
                return 1;
            if (show_view && visualizePCD(pos_args[1], type) < 0)
                return 1;
            return 0;
        }

        // 串联模式：<input.las> <output.pcd> <output.txt> [rgb|intensity]
        if ((pos_args.size() == 3 || pos_args.size() == 4) &&
            (pctools::hasExtensionCI(pos_args[0], ".las") || pctools::hasExtensionCI(pos_args[0], ".laz")) &&
            pctools::hasExtensionCI(pos_args[1], ".pcd") &&
            pctools::hasExtensionCI(pos_args[2], ".txt"))
        {
            int type = (pos_args.size() == 4) ? parseConvertType(pos_args[3]) : 2;
            if (type == 0)
            {
                cerr << "Error: invalid convert type." << endl;
                return 1;
            }
            if (las2pcd_XYZI(pos_args[0], pos_args[1]) < 0)
                return 1;
            int res = (type == 1) ? pcd2txt_RGB(pos_args[1], pos_args[2]) : pcd2txt_intensity(pos_args[1], pos_args[2]);
            if (res < 0)
                return 1;
            if (show_view && visualizePCD(pos_args[1], type) < 0)
                return 1;
            return 0;
        }

        cerr << "Error: invalid arguments. Run with --help for usage." << endl;
        return 1;
    }

    // 无参数交互模式（去除 _getch() 与末尾按键阻塞，统一行读取支持含空格路径）
    cout << "This program converts LAS to PCD (Intensity) and PCD (RGB/Intensity) to TXT." << endl;
    string las_file_path;
    if (!pctools::readInteractiveLine("Input LAS filepath:", las_file_path) ||
        (!pctools::hasExtensionCI(las_file_path, ".las") && !pctools::hasExtensionCI(las_file_path, ".laz")))
    {
        cerr << "Invalid LAS file path." << endl;
        return 1;
    }

    string output_file_path;
    if (!pctools::readInteractiveLine("Output PCD filepath:", output_file_path) ||
        !pctools::hasExtensionCI(output_file_path, ".pcd"))
    {
        cerr << "Invalid Output PCD file path." << endl;
        return 1;
    }

    clock_t time0 = clock();
    if (las2pcd_XYZI(las_file_path, output_file_path) < 0)
        return 1;
    clock_t time1 = clock();
    cout << "Take time " << (time1 - time0) / 1000.0 << "s" << endl;

    string txt_file_path;
    if (!pctools::readInteractiveLine("Output TXT filepath:", txt_file_path) ||
        !pctools::hasExtensionCI(txt_file_path, ".txt"))
    {
        cerr << "Invalid TXT file path." << endl;
        return 1;
    }

    string type_token;
    if (!pctools::readInteractiveLine("Convert Type? RGB(1) or Intensity(2):", type_token))
    {
        cerr << "Invalid convert type." << endl;
        return 1;
    }
    int type = parseConvertType(type_token);
    if (type == 0)
    {
        cerr << "Invalid convert type." << endl;
        return 1;
    }

    time0 = clock();
    int res = (type == 1) ? pcd2txt_RGB(output_file_path, txt_file_path)
                          : pcd2txt_intensity(output_file_path, txt_file_path);
    time1 = clock();
    if (res < 0)
        return 1;
    cout << "Take time " << (time1 - time0) / 1000.0 << "s" << endl;

    if (!pctools::readInteractiveYesNo("Visualization? y(yes), n(no):", show_view))
    {
        cerr << "Invalid visualization choice." << endl;
        return 1;
    }
    if (show_view && visualizePCD(output_file_path, type) < 0)
        return 1;

    return 0;
}

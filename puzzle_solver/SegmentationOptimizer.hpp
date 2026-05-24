#pragma once // only allow struct to be defined once during compilation.
#include <opencv2/opencv.hpp>
#include <vector>

struct BboxGridSearchResult 
{
    int dilation_size;
    int num_pieces_found;
    std::vector<cv::Rect> bboxes;
};

BboxGridSearchResult findOptimalBboxes(const cv::Mat& edges, int num_pieces);

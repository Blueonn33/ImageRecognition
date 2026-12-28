#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

Mat applyCLAHE(const Mat& input, double clipLimit = 2.0, Size tileSize = Size(8, 8))
{
    Mat output;
    Ptr<CLAHE> clahe = createCLAHE(clipLimit, tileSize);
    clahe->apply(input, output);
    return output;
}

int countWindows(const Mat& original, Mat& resultImage)
{
    resultImage = original.clone();

    Mat gray;
    if (original.channels() == 3)
        cvtColor(original, gray, COLOR_BGR2GRAY);
    else
        gray = original.clone();

    // 1. Подобряваме контраста с CLAHE
    Mat enhanced = applyCLAHE(gray, 2.0, Size(8, 8));

    // 2. Леко замъгляване
    Mat blurred;
    GaussianBlur(enhanced, blurred, Size(5, 5), 0);

    // 3а. Маска за 107-те прозореца (ярко белите рамки)
    Mat maskLight;
    threshold(blurred, maskLight, 190, 255, THRESH_BINARY);

    // 3б. Маска за отворения прозорец (много тъмната сянка/вътрешност)
    Mat maskDark;
    threshold(blurred, maskDark, 45, 255, THRESH_BINARY_INV);

    // 4. Комбинираме двете маски
    Mat mask;
    bitwise_or(maskLight, maskDark, mask);

    // 5. Затваряме леките прекъсвания
    Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    // 6. Намираме външните контури
    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    int windowCount = 0;

    double imgArea = original.rows * original.cols;
    double minArea = imgArea * 0.001;
    double maxArea = imgArea * 0.02;

    for (size_t i = 0; i < contours.size(); i++)
    {
        Rect bbox = boundingRect(contours[i]);
        double bboxArea = bbox.width * bbox.height;

        if (bboxArea < minArea || bboxArea > maxArea)
            continue;

        double aspectRatio = (double)bbox.width / (double)bbox.height;

        if (aspectRatio >= 0.7 && aspectRatio <= 1.35)
        {
            // Проверка за контраст (отсява парчетата стена като 73)
            Mat roi = gray(bbox);
            Scalar meanVal, stddevVal;
            meanStdDev(roi, meanVal, stddevVal);

            if (stddevVal[0] < 25.0)
                continue;

            windowCount++;
            rectangle(resultImage, bbox, Scalar(0, 255, 0), 2);
            putText(resultImage, to_string(windowCount),
                Point(bbox.x + 5, bbox.y + 20),
                FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 2);
        }
    }

    string text = "Total Windows: " + to_string(windowCount);
    putText(resultImage, text, Point(20, 40),
        FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 3);

    return windowCount;
}

int main()
{
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    Mat original = imread("C:images/windows.jpg");
    if (original.empty())
    {
        cout << "Error: Could not read the image." << endl;
        return -1;
    }

    Mat detectedImage;
    int totalWindows = countWindows(original, detectedImage);

    cout << "Total windows detected: " << totalWindows << endl;

    imwrite("windows_detected.jpg", detectedImage);

    namedWindow("Detected Windows", WINDOW_NORMAL);
    resizeWindow("Detected Windows", 800, 1000);
    imshow("Detected Windows", detectedImage);

    waitKey(0);
    return 0;
}
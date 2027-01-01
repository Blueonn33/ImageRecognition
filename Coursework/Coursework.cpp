#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>

using namespace cv;
using namespace std;

// Структура за настройка на параметрите за всяка снимка
struct WindowParams
{
    double lightThresh = 190.0;
    double darkThresh = 45.0;
    double minAreaRatio = 0.001;
    double maxAreaRatio = 0.02;
    double minAspectRatio = 0.7;
    double maxAspectRatio = 1.35;
    double minStdDev = 25.0;
    int kernelSize = 5;
};

Mat applyCLAHE(const Mat& input, double clipLimit = 2.0, Size tileSize = Size(8, 8))
{
    Mat output;
    Ptr<CLAHE> clahe = createCLAHE(clipLimit, tileSize);
    clahe->apply(input, output);
    return output;
}

int countWindows(const Mat& original, Mat& resultImage, const WindowParams& params)
{
    resultImage = original.clone();

    Mat gray;

    if (original.channels() == 3)
    {
        cvtColor(original, gray, COLOR_BGR2GRAY);
    }
    else
    {
        gray = original.clone();
    }

    // 1. Подобряваме контраста с CLAHE
    Mat enhanced = applyCLAHE(gray, 2.0, Size(8, 8));

    // 2. Леко замъгляване
    Mat blurred;
    GaussianBlur(enhanced, blurred, Size(5, 5), 0);

    // 3а. Маска за светлите рамки на прозорците
    Mat maskLight;
    threshold(blurred, maskLight, params.lightThresh, 255, THRESH_BINARY);

    // 3б. Маска за тъмната вътрешност/сянка
    Mat maskDark;
    threshold(blurred, maskDark, params.darkThresh, 255, THRESH_BINARY_INV);

    // 4. Комбинираме двете маски
    Mat mask;
    bitwise_or(maskLight, maskDark, mask);

    // 5. Затваряме леките прекъсвания
    Mat kernel = getStructuringElement(MORPH_RECT, Size(params.kernelSize, params.kernelSize));
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    // 6. Намираме външните контури
    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    double imgArea = original.rows * original.cols;
    double minArea = imgArea * params.minAreaRatio;
    double maxArea = imgArea * params.maxAreaRatio;

    // Събираме валидните прозорци във вектор, за да ги сортираме преди номерирането
    vector<Rect> validWindows;

    for (size_t i = 0; i < contours.size(); i++)
    {
        Rect bbox = boundingRect(contours[i]);
        double bboxArea = bbox.width * bbox.height;

        if (bboxArea < minArea || bboxArea > maxArea)
        {
            continue;
        }

        double aspectRatio = (double)bbox.width / (double)bbox.height;

        if (aspectRatio >= params.minAspectRatio && aspectRatio <= params.maxAspectRatio)
        {
            Mat roi = gray(bbox);
            Scalar meanVal, stddevVal;
            meanStdDev(roi, meanVal, stddevVal);

            if (stddevVal[0] < params.minStdDev)
            {
                continue;
            }

            validWindows.push_back(bbox);
        }
    }

    // 7. Сортираме отгоре надолу (по редове) и отляво надясно
    int rowTolerance = original.rows / 20; // гъвкав толеранс за един и същ ред

    sort(validWindows.begin(), validWindows.end(), [rowTolerance](const Rect& a, const Rect& b) {

        if (abs(a.y - b.y) > rowTolerance)
        {
            return a.y < b.y; // първо по ред (Y)   
        }

        return a.x < b.x;     // после по колона (X)
    });

    // 8. Рисуваме и номерираме вече подредените прозорци
    int windowCount = 0;

    for (const Rect& bbox : validWindows)
    {
        windowCount++;
        rectangle(resultImage, bbox, Scalar(0, 255, 0), 2);
        putText(resultImage, to_string(windowCount),
            Point(bbox.x + 5, bbox.y + 20),
            FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 255), 2);
    }

    string text = "Total Windows: " + to_string(windowCount);

    putText(resultImage, text, Point(20, 40),
        FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 3);

    return windowCount;
}

int main()
{
    utils::logging::setLogLevel(utils::logging::LOG_LEVEL_SILENT);

    // Списък с двете снимки и техните параметри
    vector<pair<string, WindowParams>> images = {
        { "C:/images/windows.jpg",  { 190.0, 45.0, 0.001, 0.02, 0.7, 1.35, 25.0, 5 } },
        { "C:/images/windows2.jpeg", { 255.0, 125.0, 0.002, 0.04, 0.45, 1.1,  20.0, 11 } }
    };

    for (size_t i = 0; i < images.size(); i++)
    {
        const string& path = images[i].first;
        const WindowParams& params = images[i].second;

        Mat original = imread(path);

        if (original.empty())
        {
            cout << "Error: Could not read image " << path << endl;
            continue;
        }

        Mat detectedImage;
        int totalWindows = countWindows(original, detectedImage, params);

        cout << "Image " << (i + 1) << " (" << path << ") - Total windows detected: " << totalWindows << endl;

        string outputName = "windows_detected_" + to_string(i + 1) + ".jpg";
        imwrite(outputName, detectedImage);

        string winName = "Detected Windows " + to_string(i + 1);
        namedWindow(winName, WINDOW_NORMAL);
        resizeWindow(winName, 700, 900);
        imshow(winName, detectedImage);
    }

    waitKey(0);
    return 0;
}

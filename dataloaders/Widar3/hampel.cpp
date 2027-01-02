// Optional CPU filter for the Widar3 audit. Both arrays are channel-major.
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int radius = 20;
constexpr int width = 2 * radius + 1;
constexpr double scale = 1.482602218505602;

double median(const double* ordered, int size) {
    const int mid = size / 2;
    return size % 2 ? ordered[mid] : 0.5 * (ordered[mid - 1] + ordered[mid]);
}

bool outlier(const double* window, int size, double center, double distance) {
    if (size == width) {
        // The median absolute deviation is the 21st smallest residual.
        // Count residuals that pass the strict test, starting at the median.
        int left = radius, right = radius;
        while (left && distance > 3 * (scale * (center - window[left - 1]))) --left;
        while (right + 1 < size && distance > 3 * (scale * (window[right + 1] - center))) ++right;
        return right - left >= radius;
    }
    // A shortened window can have an even number of values at the edges.
    double residuals[width];
    for (int j = 0; j < size; ++j) residuals[j] = std::abs(window[j] - center);
    std::sort(residuals, residuals + size);
    return distance > 3 * (scale * median(residuals, size));
}
}  // namespace

extern "C" int widar_hampel_20(const double* input, double* output, int frames, int channels) {
    if (frames < width || channels < 1) return 1;
    for (int c = 0; c < channels; ++c, input += frames, output += frames) {
        double window[width];
        int size = radius + 1;
        std::copy_n(input, size, window);
        std::sort(window, window + size);
        for (int i = 0; i < frames; ++i) {
            if (i > radius) {
                const double outgoing = input[i - radius - 1];
                auto pos = std::lower_bound(window, window + size, outgoing);
                if (pos == window + size || *pos != outgoing) return 2;
                --size;
                std::memmove(pos, pos + 1, (window + size - pos) * sizeof(double));
            }
            if (i && i < frames - radius) {
                const double incoming = input[i + radius];
                auto pos = std::lower_bound(window, window + size, incoming);
                std::memmove(pos + 1, pos, (window + size - pos) * sizeof(double));
                *pos = incoming;
                ++size;
            }
            const double m = median(window, size);
            output[i] = outlier(window, size, m, std::abs(input[i] - m)) ? m : input[i];
        }
    }
    return 0;
}

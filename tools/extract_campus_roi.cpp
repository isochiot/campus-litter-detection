// Lossless extraction of an integer RGB window from an upright CampusTACO image.
// Build with c++ -O2 -std=c++17 tools/extract_campus_roi.cpp -lpng -ljpeg -o extract_campus_roi
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <jpeglib.h>
#include <png.h>

struct Frame {
    int width = 0, height = 0;
    std::vector<unsigned char> pixels;
};

Frame decode(const std::string &path) {
    Frame frame;
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".png") {
        png_image image{};
        image.version = PNG_IMAGE_VERSION;
        if (!png_image_begin_read_from_file(&image, path.c_str()))
            throw std::runtime_error(image.message);
        image.format = PNG_FORMAT_RGB;
        frame.width = image.width;
        frame.height = image.height;
        frame.pixels.resize(PNG_IMAGE_SIZE(image));
        if (!png_image_finish_read(&image, nullptr, frame.pixels.data(), 0, nullptr))
            throw std::runtime_error(image.message);
        png_image_free(&image);
    } else {
        FILE *in = std::fopen(path.c_str(), "rb");
        if (!in) throw std::runtime_error("Cannot open JPEG");
        jpeg_decompress_struct c{};
        jpeg_error_mgr err{};
        c.err = jpeg_std_error(&err);
        jpeg_create_decompress(&c);
        jpeg_stdio_src(&c, in);
        jpeg_read_header(&c, TRUE);
        c.out_color_space = JCS_RGB;
        jpeg_start_decompress(&c);
        frame.width = c.output_width;
        frame.height = c.output_height;
        frame.pixels.resize(size_t(frame.width) * frame.height * 3);
        while (c.output_scanline < c.output_height) {
            JSAMPROW row = frame.pixels.data() + size_t(c.output_scanline) * frame.width * 3;
            jpeg_read_scanlines(&c, &row, 1);
        }
        jpeg_finish_decompress(&c);
        jpeg_destroy_decompress(&c);
        std::fclose(in);
    }
    return frame;
}

int main(int argc, char **argv) try {
    if (argc != 7) throw std::runtime_error("Usage: extract_campus_roi INPUT OUTPUT.png x y width height");
    const int x = std::stoi(argv[3]), y = std::stoi(argv[4]), w = std::stoi(argv[5]), h = std::stoi(argv[6]);
    Frame frame = decode(argv[1]);
    if (x < 0 || y < 0 || w <= 0 || h <= 0 || x > frame.width - w || y > frame.height - h)
        throw std::runtime_error("Crop outside image");
    png_image out{};
    out.version = PNG_IMAGE_VERSION;
    out.format = PNG_FORMAT_RGB;
    out.width = w;
    out.height = h;
    const auto *first = frame.pixels.data() + (size_t(y) * frame.width + x) * 3;
    if (!png_image_write_to_file(&out, argv[2], 0, first, frame.width * 3, nullptr))
        throw std::runtime_error(out.message);
    return EXIT_SUCCESS;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
}

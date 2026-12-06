#include <stdio.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define MAX_K 15

int use_tiling = 0;
int tile_w = 64;
int tile_h = 64;

int build_filter(float *kernel, int blur_diameter, float sigma);
int gaussian_blur(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels);
int rgb_to_grayscale(unsigned char *input_img, unsigned char *output_img, int width, int height);
int resize_bilinear(unsigned char *input_img, unsigned char *output_img, int src_width, int src_height, int dst_width, int dst_height, int num_of_channels);
int sobel_edge_filter(unsigned char *input_img, unsigned char *output_img, int width, int height);
double get_time();

int main(int argc, char **argv)
{
    if (argc > 1) use_tiling = atoi(argv[1]);
    if (argc > 2) tile_w = atoi(argv[2]);
    if (argc > 3) tile_h = atoi(argv[3]);
    if ((use_tiling != 0 && use_tiling != 1) || tile_w < 1 || tile_h < 1)
    {
        fprintf(stderr, "Usage: %s [use_tiling (0 or 1)] [tile_w] [tile_h]\n", argv[0]);
        return 1;
    }
    printf("Running with %d threads.\n", omp_get_max_threads());
    printf("Tiling %d, tile size %d x %d\n", use_tiling, tile_w, tile_h);
    int x,y,n,k;
    float filter[MAX_K * MAX_K];

    const char *filename = "Test2";
    char input_filename[256];
    char output_filename[256];
    snprintf(input_filename, sizeof(input_filename), "%s.png", filename);
    
    k = 15;
    if (build_filter(filter, k, 1.0f) != 0)
    {
        return 1;   // stop; don't use filter
    }
    
    // load the initial image
    unsigned char *data = stbi_load(input_filename, &x, &y, &n, 3);
    if (data == NULL){
        fprintf(stderr, "Failed to load %s: %s\n", input_filename, stbi_failure_reason());
        return 1;
    }

    // create an array for the output image from the first filter
    unsigned char *output_blur = (unsigned char *)malloc(x * y * 3);                  
    if (output_blur == NULL) {                                        
        fprintf(stderr, "Failed to allocate output buffer\n");   
        stbi_image_free(data);                                   
        return 1;                                                
    }   

    double start = get_time();
    // apply the first filter
    if (gaussian_blur(filter, data, output_blur, x, y, k, 3) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        return 1; // gaussian blur function did not work properly
    }
    double end = get_time();
    double cpu_time_used = end - start;

    // create the output filename and write to the output file
    snprintf(output_filename, sizeof(output_filename), "Output_%s_blur.png", filename);
    if (!stbi_write_png(output_filename, x, y, 3, output_blur, x * 3)) {
        fprintf(stderr, "Failed to write %s\n", output_filename);
        stbi_image_free(data);
        free(output_blur);
        return 1;
    }
    printf("Wrote %s\n", output_filename);
    printf("Three channel gaussian blur took %f seconds to execute.\n", cpu_time_used);
    

    // create an array for the output image from the rgb to gray filter
    unsigned char *output_gray = (unsigned char *)malloc(x * y * 3);                  
    if (output_gray == NULL) {                                        
        fprintf(stderr, "Failed to allocate output buffer\n");   
        stbi_image_free(data); 
        free(output_blur);                                  
        return 1;                                                
    }

    start = get_time();
    if (rgb_to_grayscale(data, output_gray, x, y) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        return 1; // rgb to grayscale function did not work properly
    }
    end = get_time();
    cpu_time_used = end - start;

    snprintf(output_filename, sizeof(output_filename), "Output_%s_gray.png", filename);
    if (!stbi_write_png(output_filename, x, y, 1, output_gray, x * 1)) {
        fprintf(stderr, "Failed to write %s\n", output_filename);
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        return 1;
    }
    printf("Wrote %s\n", output_filename);
    printf("RGB to Grayscale took %f seconds to execute.\n", cpu_time_used);

    unsigned char *output_gray_blur = (unsigned char *)malloc(x * y);
    if (output_gray_blur == NULL) {                                        
        fprintf(stderr, "Failed to allocate output buffer\n");   
        stbi_image_free(data);   
        free(output_blur);
        free(output_gray);                                
        return 1;                                                
    } 

    start = get_time();
    if (gaussian_blur(filter, output_gray, output_gray_blur, x, y, k, 1) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        return 1; // rgb to grayscale function did not work properly
    }
    end = get_time();
    cpu_time_used = end - start;
    
    snprintf(output_filename, sizeof(output_filename), "Output_%s_gray_blur.png", filename);
    if (!stbi_write_png(output_filename, x, y, 1, output_gray_blur, x * 1)) {
        fprintf(stderr, "Failed to write %s\n", output_filename);
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        return 1;
    }
    printf("Wrote %s\n", output_filename);
    printf("One channel gaussian blur took %f seconds to execute.\n", cpu_time_used);

    int dst_w = 640, dst_h = 640;
    unsigned char *resized = (unsigned char *)malloc(dst_w * dst_h * 3);
    if (resized == NULL) {
        fprintf(stderr, "Failed to allocate resized buffer\n");
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        return 1;
    }

    start = get_time();
    if (resize_bilinear(data, resized, x, y, dst_w, dst_h, 3) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        free(resized);
        return 1; // resize function did not work properly
    }
    end = get_time();
    cpu_time_used = end - start;
    
    snprintf(output_filename, sizeof(output_filename), "Output_%s_resized.png", filename);
    if (!stbi_write_png(output_filename, dst_w, dst_h, 3, resized, dst_w * 3)) {
        fprintf(stderr, "Failed to write %s\n", output_filename);
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        free(resized);
        return 1;
    }
    printf("Wrote %s\n", output_filename);
    printf("Image resize took %f seconds to execute.\n", cpu_time_used);
    
    unsigned char *output_sobel = (unsigned char *)malloc(x * y);
    if (output_sobel == NULL) {
        fprintf(stderr, "Failed to allocate output buffer\n");
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        free(resized);
        return 1;
    }

    start = get_time();
    if (sobel_edge_filter(output_gray, output_sobel, x, y) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        free(resized);
        free(output_sobel);
        return 1;
    }
    end = get_time();
    cpu_time_used = end - start;

    snprintf(output_filename, sizeof(output_filename), "Output_%s_sobel.png", filename);
    if (!stbi_write_png(output_filename, x, y, 1, output_sobel, x * 1)) {
        fprintf(stderr, "Failed to write %s\n", output_filename);
        stbi_image_free(data);
        free(output_blur);
        free(output_gray);
        free(output_gray_blur);
        free(resized);
        free(output_sobel);
        return 1;
    }
    printf("Wrote %s\n", output_filename);
    printf("Sobel edge filter took %f seconds to execute.\n", cpu_time_used);

    stbi_image_free(data);
    free(output_blur);
    free(output_gray);
    free(output_gray_blur);
    free(resized);
    free(output_sobel);
    return 0;
}



int build_filter(float *filter, int blur_diameter, float sigma)
{
    if(blur_diameter < 1)
    {
        fprintf(stderr, "blur_diameter must be 1 or greater. Blur did not work.\n");
        return 1;
    }else if(!(blur_diameter % 2))
    {
        fprintf(stderr, "blur_diameter must be an odd number. Blur did not work.\n");
        return 1;
    }
    else if(sigma <= 0)
    {
        fprintf(stderr, "Sigma must be greater than 0. Blur did not work.\n");
        return 1;
    }
    else if(blur_diameter > MAX_K)
    {
        fprintf(stderr, "blur_diameter must be less than or equal to %d. Blur did not work.\n", MAX_K);
        return 1;        
    }

    int r = blur_diameter / 2;
    // define blur filter
    // if blur_diameter = 5, r = 2, pixel center is at (0,0), x ranges from (-2,2), y ranges from (-2,2)

    int y = -r;
    int x = -r;
    float filter_sum = 0;
    for (int z = 0; z <blur_diameter*blur_diameter; z++)
    {
        filter[z] = expf(-(x*x + y*y) / (2.0f * sigma*sigma));
        if (x < r)
        {
            x++;
        }
        else
        {
            y++;
            x = -r;
        }
        filter_sum += filter[z]; 
    }
    
    for (int z = 0; z <blur_diameter*blur_diameter; z++)
    {
        filter[z] = filter[z] / filter_sum;
    }
    return 0;
}




int gaussian_blur(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels)
{
    //safety checks
    if (filter == NULL || input_img == NULL || output_img == NULL)
    {
        fprintf(stderr, "One or more of the three arrays are NULL.\n");
        return 1;
    }
    if (width < 1 || height < 1 )
    {
        fprintf(stderr, "Invalid image size.\n");
        return 1;
    }
    if (!(blur_diameter % 2))
    {
        fprintf(stderr, "blur_diameter must be an odd number. Blur did not work.\n");
        return 1;
    }
    if(blur_diameter > MAX_K || blur_diameter < 1)
    {
        fprintf(stderr, "blur_diameter must be less than or equal to %d and greater than or equal to 1. Blur did not work.\n", MAX_K);
        return 1;        
    }
    if (input_img == output_img) {
        fprintf(stderr, "gaussian_blur: input and output must be different buffers\n");
        return 1;
    }
    if (num_of_channels != 1 && num_of_channels != 3)
    {
        fprintf(stderr, "Number of color channels needs to be either 1 (grayscale) or 3 (rgb).\n");
        return 1;
    }
    
    // if number of channels = 3, the image data is an array of rgb rgb rgb ...
    // if number of channels = 1, the image data is just an 8bit value for each pixel
    int r = blur_diameter/2; // blur radius
    int grid_row, grid_col, i, col, row, j, x, y, idx;
    float output_pixel_r, output_pixel_g, output_pixel_b, output_pixel;
    int img_length = width*height*num_of_channels;
    int tiles_x, tiles_y, num_tiles, t, row_start, row_end, col_start, col_end;
    if (use_tiling)
    {
        tiles_x = (width + tile_w - 1) / tile_w;
        tiles_y = (height + tile_h - 1) / tile_h;
        num_tiles = tiles_x * tiles_y;
        if (num_of_channels == 3)
        {
            #pragma omp parallel for private(grid_row, grid_col, col, row, j, x, y, idx, output_pixel_r, output_pixel_g, output_pixel_b, i, row_start, row_end, col_start, col_end)
            for (t = 0; t < num_tiles; t++)
            {
                row_start = (t / tiles_x) * tile_h;
                row_end = row_start + tile_h;
                if (row_end > height)   row_end = height;
                col_start = (t % tiles_x) * tile_w;
                col_end = col_start + tile_w;
                if (col_end > width)    col_end = width;
                for (row = row_start; row < row_end; row++)
                {
                    for (col = col_start; col < col_end; col++)
                    {
                        output_pixel_r = 0;
                        output_pixel_g = 0;
                        output_pixel_b = 0;
                        j = 0;

                        if (row >= r && row < height - r && col >= r && col < width - r)
                        {
                            for (y = 0; y <= 2*r; y++)
                            {
                                for (x = 0; x <= 2*r; x++)
                                {
                                    grid_col = col + x - r;
                                    grid_row = row + y - r;

                                    idx = (width * grid_row) + grid_col;
                                    output_pixel_r += filter[j]*input_img[idx*3];
                                    output_pixel_g += filter[j]*input_img[idx*3 + 1];
                                    output_pixel_b += filter[j]*input_img[idx*3 + 2];
                                    j++;
                                }
                            }
                        }
                        else
                        {
                            for (y = 0; y <= 2*r; y++)
                            {
                                for (x = 0; x <= 2*r; x++)
                                {
                                    grid_col = col + x - r;
                                    grid_row = row + y - r;

                                    if (grid_row < 0)   grid_row = 0;
                                    if (grid_row > height-1)    grid_row = height - 1;
                                    if (grid_col < 0)   grid_col = 0;
                                    if (grid_col > width-1)     grid_col = width - 1;

                                    idx = (width * grid_row) + grid_col;
                                    output_pixel_r += filter[j]*input_img[idx*3];
                                    output_pixel_g += filter[j]*input_img[idx*3 + 1];
                                    output_pixel_b += filter[j]*input_img[idx*3 + 2];
                                    j++;
                                }
                            }
                        }
                        i = (row * width + col) * 3;
                        output_img[i] = (unsigned char)(output_pixel_r + 0.5f);
                        output_img[i + 1] = (unsigned char)(output_pixel_g + 0.5f);
                        output_img[i + 2] = (unsigned char)(output_pixel_b + 0.5f);
                    }
                }
            }
        }
        else
        {
            #pragma omp parallel for private(grid_row, grid_col, col, row, j, x, y, idx, output_pixel, i, row_start, row_end, col_start, col_end)
            for (t = 0; t < num_tiles; t++)
            {
                row_start = (t / tiles_x) * tile_h;
                row_end = row_start + tile_h;
                if (row_end > height)   row_end = height;
                col_start = (t % tiles_x) * tile_w;
                col_end = col_start + tile_w;
                if (col_end > width)    col_end = width;
                for (row = row_start; row < row_end; row++)
                {
                    for (col = col_start; col < col_end; col++)
                    {
                        output_pixel = 0;
                        j = 0;

                        if (row >= r && row < height - r && col >= r && col < width - r)
                        {
                            for (y = 0; y <= 2*r; y++)
                            {
                                for (x = 0; x <= 2*r; x++)
                                {
                                    grid_col = col + x - r;
                                    grid_row = row + y - r;

                                    idx = (width * grid_row) + grid_col;
                                    output_pixel += filter[j]*input_img[idx];
                                    j++;
                                }
                            }
                        }
                        else
                        {
                            for (y = 0; y <= 2*r; y++)
                            {
                                for (x = 0; x <= 2*r; x++)
                                {
                                    grid_col = col + x - r;
                                    grid_row = row + y - r;

                                    if (grid_row < 0)   grid_row = 0;
                                    if (grid_row > height-1)    grid_row = height - 1;
                                    if (grid_col < 0)   grid_col = 0;
                                    if (grid_col > width-1)     grid_col = width - 1;

                                    idx = (width * grid_row) + grid_col;
                                    output_pixel += filter[j]*input_img[idx];
                                    j++;
                                }
                            }
                        }
                        i = row * width + col;
                        output_img[i] = (unsigned char)(output_pixel + 0.5f);
                    }
                }
            }
        }
        return 0;
    }
    if (num_of_channels == 3)
    {
        #pragma omp parallel for private(grid_row, grid_col, col, row, j, x, y, idx, output_pixel_r, output_pixel_g, output_pixel_b)
        for (i = 0; i < img_length; i += 3)
        {
            col = (i / 3) % width;
            row = (i / 3) / width;

            output_pixel_r = 0;
            output_pixel_g = 0;
            output_pixel_b = 0;
            j = 0;

            if (row >= r && row < height - r && col >= r && col < width - r)
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        grid_col = col + x - r;
                        grid_row = row + y - r;

                        idx = (width * grid_row) + grid_col;
                        output_pixel_r += filter[j]*input_img[idx*3];
                        output_pixel_g += filter[j]*input_img[idx*3 + 1];
                        output_pixel_b += filter[j]*input_img[idx*3 + 2];
                        j++;
                    }
                }
            }
            else
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        grid_col = col + x - r;
                        grid_row = row + y - r;
                        if (grid_row < 0)   grid_row = 0;
                        if (grid_row > height-1)    grid_row = height - 1;
                        if (grid_col < 0)   grid_col = 0;
                        if (grid_col > width-1)     grid_col = width - 1;

                        idx = (width * grid_row) + grid_col;
                        output_pixel_r += filter[j]*input_img[idx*3];
                        output_pixel_g += filter[j]*input_img[idx*3 + 1];
                        output_pixel_b += filter[j]*input_img[idx*3 + 2];
                        j++;
                    }
                }
            }
            output_img[i] = (unsigned char)(output_pixel_r + 0.5f);
            output_img[i + 1] = (unsigned char)(output_pixel_g + 0.5f);
            output_img[i + 2] = (unsigned char)(output_pixel_b + 0.5f);
        }
    }
    else
    {
        #pragma omp parallel for private(grid_row, grid_col, col, row, j, x, y, idx, output_pixel)
        for (i = 0; i < img_length; i += 1)
        {
            col = i % width;
            row = i / width;

            output_pixel = 0;
            j = 0;

            if (row >= r && row < height - r && col >= r && col < width - r)
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        grid_col = col + x - r;
                        grid_row = row + y - r;

                        idx = (width * grid_row) + grid_col;
                        output_pixel += filter[j]*input_img[idx];
                        j++;
                    }
                }
            }
            else
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        grid_col = col + x - r;
                        grid_row = row + y - r;
                        if (grid_row < 0)   grid_row = 0;
                        if (grid_row > height-1)    grid_row = height - 1;
                        if (grid_col < 0)   grid_col = 0;
                        if (grid_col > width-1)     grid_col = width - 1;

                        idx = (width * grid_row) + grid_col;
                        output_pixel += filter[j]*input_img[idx];
                        j++;
                    }
                }
            }
            output_img[i] = (unsigned char)(output_pixel + 0.5f);
        }
    }
    return 0;
}


int rgb_to_grayscale(unsigned char *input_img, unsigned char *output_img, int width, int height)
{
    //safety checks
    if (width < 1 || height < 1 )
    {
        fprintf(stderr, "Invalid image size.\n");
        return 1;
    }
    if (input_img == output_img) {
        fprintf(stderr, "rgb_to_grayscale: input and output must be different buffers\n");
        return 1;
    }

    int img_length = width*height;
    int i;
    #pragma omp parallel for
    for (i = 0; i < img_length; i += 1)
    {
        output_img[i] = (unsigned char)(0.299f*input_img[(i*3)] + 0.587f*input_img[(i*3)+1] + 0.114f*input_img[(i*3)+2] + 0.5f);
    }
    return 0;
}


int resize_bilinear(unsigned char *input_img, unsigned char *output_img, int src_width, int src_height, int dst_width, int dst_height, int num_of_channels)
{
    //safety checks
    if (input_img == NULL || output_img == NULL)
    {
        fprintf(stderr, "One or more of the image arrays are NULL.\n");
        return 1;
    }
    if (src_width < 1 || src_height < 1 || dst_width < 1 || dst_height < 1)
    {
        fprintf(stderr, "Invalid image size.\n");
        return 1;
    }
    if (input_img == output_img) {
        fprintf(stderr, "resize_bilinear: input and output must be different buffers\n");
        return 1;
    }
    if (num_of_channels != 1 && num_of_channels != 3)
    {
        fprintf(stderr, "Number of color channels needs to be either 1 (grayscale) or 3 (rgb).\n");
        return 1;
    }

    // for each output pixel, find where it lands in the input image, then blend the 4 nearest input pixels
    float scale_x = (float)src_width / dst_width;
    float scale_y = (float)src_height / dst_height;
    int dst_row, dst_col, c, x0, x1, y0, y1;
    float src_x, src_y, frac_x, frac_y, p00, p10, p01, p11, top, bottom, value;

    #pragma omp parallel for private(dst_col, c, x0, x1, y0, y1, src_x, src_y, frac_x, frac_y, p00, p10, p01, p11, top, bottom, value)
    for (dst_row = 0; dst_row < dst_height; dst_row++)
    {
        // +0.5 / -0.5 aligns pixel centers (same convention as OpenCV)
        src_y = (dst_row + 0.5f) * scale_y - 0.5f;
        y0 = (int)floorf(src_y); // floorf, not an int cast, because src_y can be negative
        frac_y = src_y - y0;     // must be computed before y0 gets clamped
        y1 = y0 + 1;
        // clamp the edges
        if (y0 < 0)   y0 = 0;
        if (y0 > src_height-1)   y0 = src_height - 1;
        if (y1 < 0)   y1 = 0;
        if (y1 > src_height-1)   y1 = src_height - 1;

        for (dst_col = 0; dst_col < dst_width; dst_col++)
        {
            src_x = (dst_col + 0.5f) * scale_x - 0.5f;
            x0 = (int)floorf(src_x);
            frac_x = src_x - x0;
            x1 = x0 + 1;
            // clamp the edges
            if (x0 < 0)   x0 = 0;
            if (x0 > src_width-1)   x0 = src_width - 1;
            if (x1 < 0)   x1 = 0;
            if (x1 > src_width-1)   x1 = src_width - 1;

            for (c = 0; c < num_of_channels; c++) // works for both 1 and 3 channels
            {
                p00 = input_img[(y0 * src_width + x0) * num_of_channels + c];
                p10 = input_img[(y0 * src_width + x1) * num_of_channels + c];
                p01 = input_img[(y1 * src_width + x0) * num_of_channels + c];
                p11 = input_img[(y1 * src_width + x1) * num_of_channels + c];

                top = p00 * (1.0f - frac_x) + p10 * frac_x;
                bottom = p01 * (1.0f - frac_x) + p11 * frac_x;
                value = top * (1.0f - frac_y) + bottom * frac_y;

                output_img[(dst_row * dst_width + dst_col) * num_of_channels + c] = (unsigned char)(value + 0.5f);
            }
        }
    }
    return 0;
}


int sobel_edge_filter(unsigned char *input_img, unsigned char *output_img, int width, int height)
{
    if (input_img == NULL || output_img == NULL)
    {
        fprintf(stderr, "One or more of the image arrays are NULL.\n");
        return 1;
    }
    if (width < 1 || height < 1 )
    {
        fprintf(stderr, "Invalid image size.\n");
        return 1;
    }
    if (input_img == output_img) {
        fprintf(stderr, "sobel_edge_filter: input and output must be different buffers\n");
        return 1;
    }

    int sobel_x[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    int sobel_y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    int grid_row, grid_col, row, col, j, x, y, idx;
    int gradient_x, gradient_y;
    float magnitude;
    int tiles_x, tiles_y, num_tiles, t, row_start, row_end, col_start, col_end;

    if (use_tiling)
    {
        tiles_x = (width + tile_w - 1) / tile_w;
        tiles_y = (height + tile_h - 1) / tile_h;
        num_tiles = tiles_x * tiles_y;
        #pragma omp parallel for private(grid_row, grid_col, col, row, j, x, y, idx, gradient_x, gradient_y, magnitude, row_start, row_end, col_start, col_end)
        for (t = 0; t < num_tiles; t++)
        {
            row_start = (t / tiles_x) * tile_h;
            row_end = row_start + tile_h;
            if (row_end > height)   row_end = height;
            col_start = (t % tiles_x) * tile_w;
            col_end = col_start + tile_w;
            if (col_end > width)    col_end = width;
            for (row = row_start; row < row_end; row++)
            {
                for (col = col_start; col < col_end; col++)
                {
                    j = 0;
                    gradient_x = 0;
                    gradient_y = 0;

                    if (row >= 1 && row < height - 1 && col >= 1 && col < width - 1)
                    {
                        for (y = 0; y <= 2; y++)
                        {
                            for (x = 0; x <= 2; x++)
                            {
                                grid_col = col + x - 1;
                                grid_row = row + y - 1;

                                idx = (width * grid_row) + grid_col;
                                gradient_x += sobel_x[j]*input_img[idx];
                                gradient_y += sobel_y[j]*input_img[idx];
                                j++;
                            }
                        }
                    }
                    else
                    {
                        for (y = 0; y <= 2; y++)
                        {
                            for (x = 0; x <= 2; x++)
                            {
                                grid_col = col + x - 1;
                                grid_row = row + y - 1;

                                if (grid_row < 0)   grid_row = 0;
                                if (grid_row > height-1)    grid_row = height - 1;
                                if (grid_col < 0)   grid_col = 0;
                                if (grid_col > width-1)     grid_col = width - 1;

                                idx = (width * grid_row) + grid_col;
                                gradient_x += sobel_x[j]*input_img[idx];
                                gradient_y += sobel_y[j]*input_img[idx];
                                j++;
                            }
                        }
                    }

                    magnitude = sqrtf((float)(gradient_x*gradient_x + gradient_y*gradient_y));
                    if (magnitude > 255.0f)   magnitude = 255.0f;
                    output_img[row*width + col] = (unsigned char)(magnitude + 0.5f);
                }
            }
        }
        return 0;
    }

    #pragma omp parallel for private(grid_row, grid_col, col, j, x, y, idx, gradient_x, gradient_y, magnitude)
    for (row = 0; row < height; row++)
    {
        for (col = 0; col < width; col++)
        {
            j = 0;
            gradient_x = 0;
            gradient_y = 0;

            if (row >= 1 && row < height - 1 && col >= 1 && col < width - 1)
            {
                for (y = 0; y <= 2; y++)
                {
                    for (x = 0; x <= 2; x++)
                    {
                        grid_col = col + x - 1;
                        grid_row = row + y - 1;

                        idx = (width * grid_row) + grid_col;
                        gradient_x += sobel_x[j]*input_img[idx];
                        gradient_y += sobel_y[j]*input_img[idx];
                        j++;
                    }
                }
            }
            else
            {
                for (y = 0; y <= 2; y++)
                {
                    for (x = 0; x <= 2; x++)
                    {
                        grid_col = col + x - 1;
                        grid_row = row + y - 1;

                        if (grid_row < 0)   grid_row = 0;
                        if (grid_row > height-1)    grid_row = height - 1;
                        if (grid_col < 0)   grid_col = 0;
                        if (grid_col > width-1)     grid_col = width - 1;

                        idx = (width * grid_row) + grid_col;
                        gradient_x += sobel_x[j]*input_img[idx];
                        gradient_y += sobel_y[j]*input_img[idx];
                        j++;
                    }
                }
            }

            magnitude = sqrtf((float)(gradient_x*gradient_x + gradient_y*gradient_y));
            if (magnitude > 255.0f)   magnitude = 255.0f;
            output_img[row*width + col] = (unsigned char)(magnitude + 0.5f);
        }
    }
    return 0;
}


double get_time()
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
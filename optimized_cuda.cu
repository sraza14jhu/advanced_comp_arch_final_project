#include <stdio.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <chrono>

#define MAX_K 15

int block_x = 16;
int block_y = 16;
int use_tiling = 1;
int coarsen = 1;

int build_filter(float *kernel, int blur_diameter, float sigma);
int gaussian_blur(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels);
int rgb_to_grayscale(unsigned char *input_img, unsigned char *output_img, int width, int height);
int resize_bilinear(unsigned char *input_img, unsigned char *output_img, int src_width, int src_height, int dst_width, int dst_height, int num_of_channels);
int sobel_edge_filter(unsigned char *input_img, unsigned char *output_img, int width, int height);
double get_time();
__global__ void rgb_to_grayscale_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen);
__global__ void gaussian_blur_kernel(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels, int coarsen);
__global__ void gaussian_blur_tiled_kernel(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels, int coarsen);
__global__ void resize_bilinear_kernel(unsigned char *input_img, unsigned char *output_img, int src_width, int src_height, int dst_width, int dst_height, int num_of_channels, int coarsen);
__global__ void sobel_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen);
__global__ void sobel_tiled_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen);


int main(int argc, char **argv)
{
    if (argc > 1) block_x = atoi(argv[1]);
    if (argc > 2) block_y = atoi(argv[2]);
    if (argc > 3) use_tiling = atoi(argv[3]);
    if (argc > 4) coarsen = atoi(argv[4]);
    if (block_x < 1 || block_y < 1 || coarsen < 1 || (use_tiling != 0 && use_tiling != 1))
    {
        fprintf(stderr, "Usage: %s [block_x] [block_y] [use_tiling (0 or 1)] [coarsen]\n", argv[0]);
        return 1;
    }
    printf("Block size %d x %d, tiling %d, coarsening %d\n", block_x, block_y, use_tiling, coarsen);

    double start, end;
    double cpu_time_used;
    start = get_time();
    cudaFree(0);
    end = get_time();
    cpu_time_used = end - start;
    printf("Time to warm up CUDA took %f seconds to execute.\n", cpu_time_used);

    int x,y,n,k;
    float filter[MAX_K * MAX_K];

    const char *filename = "Test2";
    char input_filename[256];
    char output_filename[256];
    snprintf(input_filename, sizeof(input_filename), "%s.png", filename);

    k = 15;
    if (build_filter(filter, k, 1.0f) != 0)
    {
        return 1;   // don't use filter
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

    start = get_time();
    // apply the first filter
    if (gaussian_blur(filter, data, output_blur, x, y, k, 3) != 0)
    {
        stbi_image_free(data);
        free(output_blur);
        return 1; // gaussian blur function did not work properly
    }
    end = get_time();
    cpu_time_used = end - start;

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

    // if number of channels = 3, the image data is an array of rgb rgb rgb repeatedly
    // if number of channels = 1, the image data is just an 8 bit value for each pixel

    // allocate space in the device (GPU) memory to hold copies of the filter, input_img and output_img
    float *d_filter;
    unsigned char *d_input_img, *d_output_img;
    int size = width*height*num_of_channels*sizeof(unsigned char); // the input and output images are the same size
    int filter_size = blur_diameter*blur_diameter*sizeof(float);
    double start, end;
    double cpu_time_used;

    start = get_time();
    cudaMalloc((void**)&d_filter, filter_size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the filter (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMalloc((void**)&d_input_img, size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the input image (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMalloc((void**)&d_output_img, size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the output image (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMemcpy(d_filter, filter, filter_size, cudaMemcpyHostToDevice);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the filter from CPU to GPU (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMemcpy(d_input_img, input_img, size, cudaMemcpyHostToDevice);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the input image from CPU to GPU (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    dim3 block(block_x, block_y);
    dim3 grid((width + block_x*coarsen - 1) / (block_x*coarsen), (height + block_y - 1) / block_y);

    start = get_time();
    if (use_tiling)
    {
        int tile_r = blur_diameter/2;
        int shared_bytes = (block_x*coarsen + 2*tile_r) * (block_y + 2*tile_r) * num_of_channels;
        gaussian_blur_tiled_kernel<<<grid, block, shared_bytes>>>(d_filter, d_input_img, d_output_img, width, height, blur_diameter, num_of_channels, coarsen);
    }
    else
    {
        gaussian_blur_kernel<<<grid, block>>>(d_filter, d_input_img, d_output_img, width, height, blur_diameter, num_of_channels, coarsen);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "Launch failed: %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err)); return 1; }
    end = get_time();
    cpu_time_used = end - start;
    printf("Running the gaussian blur kernel (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMemcpy(output_img, d_output_img, size, cudaMemcpyDeviceToHost);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the output image from GPU to CPU (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaFree(d_filter);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the filter (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaFree(d_input_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the input image (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaFree(d_output_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the output image (%d channel blur) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    return 0;
}


__global__
void gaussian_blur_kernel(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels, int coarsen)
{
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int first_col = blockIdx.x*blockDim.x*coarsen + threadIdx.x;
    int r = blur_diameter/2; // blur radius
    int k, col, grid_row, grid_col, x, y, idx;
    int j;
    float output_pixel_r;
    float output_pixel_g;
    float output_pixel_b;
    float output_pixel;

    for (k = 0; k < coarsen; k++)
    {
        col = first_col + k*blockDim.x;
        if (col < width && row < height)
        {
            j = 0;
            output_pixel_r = 0;
            output_pixel_g = 0;
            output_pixel_b = 0;
            output_pixel = 0;

            if (num_of_channels == 3)
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        // grid row and grid col are the row and col vals for the part of the img data that is being multiplied by the filter
                        grid_col = col + x - r;
                        grid_row = row + y - r;

                        if (grid_row < 0)   grid_row = 0;
                        if (grid_row > height-1)    grid_row = height - 1;
                        if (grid_col < 0)   grid_col = 0;
                        if (grid_col > width-1)     grid_col = width - 1;

                        idx = (width * grid_row) + grid_col; //index of the img pixel being multiplied by the filter
                        output_pixel_r += filter[j]*input_img[idx*3];
                        output_pixel_g += filter[j]*input_img[idx*3 + 1];
                        output_pixel_b += filter[j]*input_img[idx*3 + 2];
                        j++;
                    }
                }
            }
            else // if num_of_channels == 1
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

            int outOffset = (row*width + col) * num_of_channels;
            if (num_of_channels == 3)
            {
                output_img[outOffset] = (unsigned char)(output_pixel_r + 0.5f);
                output_img[outOffset + 1] = (unsigned char)(output_pixel_g + 0.5f);
                output_img[outOffset + 2] = (unsigned char)(output_pixel_b + 0.5f);
            }
            else // if num_of_channels == 1
            {
                output_img[outOffset] = (unsigned char)(output_pixel + 0.5f);
            }
        }
    }
}


__global__
void gaussian_blur_tiled_kernel(float *filter, unsigned char *input_img, unsigned char *output_img, int width, int height, int blur_diameter, int num_of_channels, int coarsen)
{
    extern __shared__ unsigned char tile[];
    int r = blur_diameter/2; // blur radius
    int tile_w = blockDim.x*coarsen + 2*r;
    int tile_h = blockDim.y + 2*r;
    int tile_col0 = blockIdx.x*blockDim.x*coarsen - r;
    int tile_row0 = blockIdx.y*blockDim.y - r;
    int tid = threadIdx.y*blockDim.x + threadIdx.x;
    int num_threads = blockDim.x*blockDim.y;
    int i, c, tile_x, tile_y, img_x, img_y;

    for (i = tid; i < tile_w*tile_h; i += num_threads)
    {
        tile_y = i / tile_w;
        tile_x = i % tile_w;
        img_y = tile_row0 + tile_y;
        img_x = tile_col0 + tile_x;

        if (img_y < 0)   img_y = 0;
        if (img_y > height-1)    img_y = height - 1;
        if (img_x < 0)   img_x = 0;
        if (img_x > width-1)     img_x = width - 1;

        for (c = 0; c < num_of_channels; c++)
        {
            tile[i*num_of_channels + c] = input_img[(img_y*width + img_x)*num_of_channels + c];
        }
    }
    __syncthreads();

    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int k, col, x, y, idx;
    int j;
    float output_pixel_r;
    float output_pixel_g;
    float output_pixel_b;
    float output_pixel;

    for (k = 0; k < coarsen; k++)
    {
        col = blockIdx.x*blockDim.x*coarsen + k*blockDim.x + threadIdx.x;
        if (col < width && row < height)
        {
            j = 0;
            output_pixel_r = 0;
            output_pixel_g = 0;
            output_pixel_b = 0;
            output_pixel = 0;

            if (num_of_channels == 3)
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        idx = (threadIdx.y + y)*tile_w + (k*blockDim.x + threadIdx.x + x);
                        output_pixel_r += filter[j]*tile[idx*3];
                        output_pixel_g += filter[j]*tile[idx*3 + 1];
                        output_pixel_b += filter[j]*tile[idx*3 + 2];
                        j++;
                    }
                }
            }
            else // if num_of_channels == 1
            {
                for (y = 0; y <= 2*r; y++)
                {
                    for (x = 0; x <= 2*r; x++)
                    {
                        idx = (threadIdx.y + y)*tile_w + (k*blockDim.x + threadIdx.x + x);
                        output_pixel += filter[j]*tile[idx];
                        j++;
                    }
                }
            }

            int outOffset = (row*width + col) * num_of_channels;
            if (num_of_channels == 3)
            {
                output_img[outOffset] = (unsigned char)(output_pixel_r + 0.5f);
                output_img[outOffset + 1] = (unsigned char)(output_pixel_g + 0.5f);
                output_img[outOffset + 2] = (unsigned char)(output_pixel_b + 0.5f);
            }
            else // if num_of_channels == 1
            {
                output_img[outOffset] = (unsigned char)(output_pixel + 0.5f);
            }
        }
    }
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


    // allocate space in the device (GPU) memory to hold copies of input_img and output_img
    unsigned char *d_input_img, *d_output_img;
    int img_length = width*height;
    int size = 3 * img_length * sizeof(unsigned char);
    double start, end;
    double cpu_time_used;

    start = get_time();
    cudaMalloc((void**)&d_input_img, size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the input image took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaMalloc((void**)&d_output_img, size/3);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the output image took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaMemcpy(d_input_img, input_img, size, cudaMemcpyHostToDevice);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the input image from CPU to GPU took %f seconds to execute.\n", cpu_time_used);

    dim3 block(block_x, block_y);
    dim3 grid((width + block_x*coarsen - 1) / (block_x*coarsen), (height + block_y - 1) / block_y);


    rgb_to_grayscale_kernel<<<grid, block>>>(d_input_img, d_output_img, width, height, coarsen);
    cudaError_t err = cudaGetLastError();   // catches a failed launch
    if (err != cudaSuccess) { fprintf(stderr, "Launch failed: %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaDeviceSynchronize();          // catches errors while the kernel runs
    if (err != cudaSuccess) { fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err)); return 1; }
    
    start = get_time();
    cudaMemcpy(output_img, d_output_img, size/3, cudaMemcpyDeviceToHost);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the output image from GPU to CPU took %f seconds to execute.\n", cpu_time_used);

    //for (int i = 0; i < img_length; i += 1)
    //{
    //    output_img[i] = (unsigned char)(0.299f*input_img[(i*3)] + 0.587f*input_img[(i*3)+1] + 0.114f*input_img[(i*3)+2] + 0.5f);
    //}

    start = get_time();
    cudaFree(d_input_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the input image took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaFree(d_output_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the output image took %f seconds to execute.\n", cpu_time_used);

    return 0;
}


__global__
void rgb_to_grayscale_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen)
{
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int first_col = blockIdx.x*blockDim.x*coarsen + threadIdx.x;
    int k, col;

    for (k = 0; k < coarsen; k++)
    {
        col = first_col + k*blockDim.x;
        if (col < width && row < height)
        {
            int grayOffset = row*width + col;
            int rgbOffset = grayOffset * 3;
            unsigned char r = input_img[rgbOffset];
            unsigned char g = input_img[rgbOffset + 1];
            unsigned char b = input_img[rgbOffset + 2];
            output_img[grayOffset] = (unsigned char)(0.299f*r + 0.587f*g + 0.114f*b +0.5f);
        }
    }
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


    unsigned char *d_input_img, *d_output_img;
    int input_img_length = src_width*src_height;
    int input_size = num_of_channels * input_img_length * sizeof(unsigned char);
    int output_img_length = dst_width*dst_height;
    int output_size = num_of_channels * output_img_length * sizeof(unsigned char);
    double start, end;
    double cpu_time_used;

    start = get_time();
    cudaMalloc((void**)&d_input_img, input_size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the input image (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMalloc((void**)&d_output_img, output_size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the output image (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMemcpy(d_input_img, input_img, input_size, cudaMemcpyHostToDevice);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the input image from CPU to GPU (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);


    dim3 block(block_x, block_y);
    dim3 grid((dst_width + block_x*coarsen - 1) / (block_x*coarsen), (dst_height + block_y - 1) / block_y);

    start = get_time();
    resize_bilinear_kernel<<<grid, block>>>(d_input_img, d_output_img, src_width, src_height, dst_width, dst_height, num_of_channels, coarsen);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "Launch failed: %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err)); return 1; }
    end = get_time();
    cpu_time_used = end - start;
    printf("Running the resize kernel (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaMemcpy(output_img, d_output_img, output_size, cudaMemcpyDeviceToHost);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the output image from GPU to CPU (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaFree(d_input_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the input image (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    start = get_time();
    cudaFree(d_output_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the output image (%d channel resize) took %f seconds to execute.\n", num_of_channels, cpu_time_used);

    return 0;
}


__global__
void resize_bilinear_kernel(unsigned char *input_img, unsigned char *output_img, int src_width, int src_height, int dst_width, int dst_height, int num_of_channels, int coarsen)
{
    int dst_row = blockIdx.y*blockDim.y + threadIdx.y;
    int first_col = blockIdx.x*blockDim.x*coarsen + threadIdx.x;
    int k, dst_col;

    for (k = 0; k < coarsen; k++)
    {
        dst_col = first_col + k*blockDim.x;
        if (dst_col < dst_width && dst_row < dst_height)
        {
            float scale_x = (float)src_width / dst_width;
            float scale_y = (float)src_height / dst_height;
            int c, x0, x1, y0, y1;
            float src_x, src_y, frac_x, frac_y, p00, p10, p01, p11, top, bottom, value;

            src_y = (dst_row + 0.5f) * scale_y - 0.5f;
            y0 = (int)floorf(src_y);
            frac_y = src_y - y0;
            y1 = y0 + 1;

            if (y0 < 0)   y0 = 0;
            if (y0 > src_height-1)   y0 = src_height - 1;
            if (y1 < 0)   y1 = 0;
            if (y1 > src_height-1)   y1 = src_height - 1;

            src_x = (dst_col + 0.5f) * scale_x - 0.5f;
            x0 = (int)floorf(src_x);
            frac_x = src_x - x0;
            x1 = x0 + 1;

            if (x0 < 0)   x0 = 0;
            if (x0 > src_width-1)   x0 = src_width - 1;
            if (x1 < 0)   x1 = 0;
            if (x1 > src_width-1)   x1 = src_width - 1;

            for (c = 0; c < num_of_channels; c++) // works for 1 and 3 channels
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

    unsigned char *d_input_img, *d_output_img;
    int size = width*height*sizeof(unsigned char);
    double start, end;
    double cpu_time_used;

    start = get_time();
    cudaMalloc((void**)&d_input_img, size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the input image (sobel) took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaMalloc((void**)&d_output_img, size);
    end = get_time();
    cpu_time_used = end - start;
    printf("Allocating space on the GPU for the output image (sobel) took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaMemcpy(d_input_img, input_img, size, cudaMemcpyHostToDevice);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the input image from CPU to GPU (sobel) took %f seconds to execute.\n", cpu_time_used);

    dim3 block(block_x, block_y);
    dim3 grid((width + block_x*coarsen - 1) / (block_x*coarsen), (height + block_y - 1) / block_y);

    start = get_time();
    if (use_tiling)
    {
        int shared_bytes = (block_x*coarsen + 2) * (block_y + 2);
        sobel_tiled_kernel<<<grid, block, shared_bytes>>>(d_input_img, d_output_img, width, height, coarsen);
    }
    else
    {
        sobel_kernel<<<grid, block>>>(d_input_img, d_output_img, width, height, coarsen);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "Launch failed: %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "Kernel failed: %s\n", cudaGetErrorString(err)); return 1; }
    end = get_time();
    cpu_time_used = end - start;
    printf("Running the sobel kernel (sobel) took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaMemcpy(output_img, d_output_img, size, cudaMemcpyDeviceToHost);
    end = get_time();
    cpu_time_used = end - start;
    printf("Copying the output image from GPU to CPU (sobel) took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaFree(d_input_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the input image (sobel) took %f seconds to execute.\n", cpu_time_used);

    start = get_time();
    cudaFree(d_output_img);
    end = get_time();
    cpu_time_used = end - start;
    printf("Freeing GPU memory for the output image (sobel) took %f seconds to execute.\n", cpu_time_used);

    return 0;
}


__global__
void sobel_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen)
{
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int first_col = blockIdx.x*blockDim.x*coarsen + threadIdx.x;
    int sobel_x[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    int sobel_y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    int k, col, grid_row, grid_col, x, y, idx, j;
    int gradient_x, gradient_y;
    float magnitude;

    for (k = 0; k < coarsen; k++)
    {
        col = first_col + k*blockDim.x;
        if (col < width && row < height)
        {
            j = 0;
            gradient_x = 0;
            gradient_y = 0;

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

            magnitude = sqrtf((float)(gradient_x*gradient_x + gradient_y*gradient_y));
            if (magnitude > 255.0f)   magnitude = 255.0f;
            output_img[row*width + col] = (unsigned char)(magnitude + 0.5f);
        }
    }
}


__global__
void sobel_tiled_kernel(unsigned char *input_img, unsigned char *output_img, int width, int height, int coarsen)
{
    extern __shared__ unsigned char tile[];
    int sobel_x[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    int sobel_y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    int tile_w = blockDim.x*coarsen + 2;
    int tile_h = blockDim.y + 2;
    int tile_col0 = blockIdx.x*blockDim.x*coarsen - 1;
    int tile_row0 = blockIdx.y*blockDim.y - 1;
    int tid = threadIdx.y*blockDim.x + threadIdx.x;
    int num_threads = blockDim.x*blockDim.y;
    int i, tile_x, tile_y, img_x, img_y;

    for (i = tid; i < tile_w*tile_h; i += num_threads)
    {
        tile_y = i / tile_w;
        tile_x = i % tile_w;
        img_y = tile_row0 + tile_y;
        img_x = tile_col0 + tile_x;

        if (img_y < 0)   img_y = 0;
        if (img_y > height-1)    img_y = height - 1;
        if (img_x < 0)   img_x = 0;
        if (img_x > width-1)     img_x = width - 1;

        tile[i] = input_img[img_y*width + img_x];
    }
    __syncthreads();

    int row = blockIdx.y*blockDim.y + threadIdx.y;
    int k, col, x, y, idx, j;
    int gradient_x, gradient_y;
    float magnitude;

    for (k = 0; k < coarsen; k++)
    {
        col = blockIdx.x*blockDim.x*coarsen + k*blockDim.x + threadIdx.x;
        if (col < width && row < height)
        {
            j = 0;
            gradient_x = 0;
            gradient_y = 0;

            for (y = 0; y <= 2; y++)
            {
                for (x = 0; x <= 2; x++)
                {
                    idx = (threadIdx.y + y)*tile_w + (k*blockDim.x + threadIdx.x + x);
                    gradient_x += sobel_x[j]*tile[idx];
                    gradient_y += sobel_y[j]*tile[idx];
                    j++;
                }
            }

            magnitude = sqrtf((float)(gradient_x*gradient_x + gradient_y*gradient_y));
            if (magnitude > 255.0f)   magnitude = 255.0f;
            output_img[row*width + col] = (unsigned char)(magnitude + 0.5f);
        }
    }
}


double get_time()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
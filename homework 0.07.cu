#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cuda_runtime.h>

// ===================================================================================
// Helper for CUDA Error Handling
// ===================================================================================
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        exit(1);
    }
}

// ===================================================================================
// Data Loading Functions (Unchanged)
// ===================================================================================
std::vector<std::vector<float>> read_mnist_images(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_images = 0, num_rows = 0, num_cols = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_images, 4); num_images = __builtin_bswap32(num_images);
    file.read((char*)&num_rows, 4); num_rows = __builtin_bswap32(num_rows);
    file.read((char*)&num_cols, 4); num_cols = __builtin_bswap32(num_cols);
    std::vector<std::vector<float>> images(num_images, std::vector<float>(num_rows * num_cols));
    std::vector<unsigned char> buffer(num_rows * num_cols);
    for (int i = 0; i < num_images; ++i) {
        file.read((char*)buffer.data(), buffer.size());
        for (size_t j = 0; j < buffer.size(); ++j) {
            images[i][j] = (static_cast<float>(buffer[j]) / 255.0f - 0.5f) / 0.5f; 
        }
    }
    return images;
}

std::vector<int> read_mnist_labels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_items = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_items, 4); num_items = __builtin_bswap32(num_items);
    std::vector<int> labels(num_items);
    std::vector<unsigned char> buffer(num_items);
    file.read((char*)buffer.data(), num_items);
    for(int i = 0; i < num_items; ++i) { labels[i] = static_cast<int>(buffer[i]); }
    return labels;
}

std::vector<float> read_param(const std::string& path) {
    std::ifstream file(path);
    if (!file) { std::cerr << "Cannot open parameter file: " << path << std::endl; return {}; }
    std::vector<float> params; float param;
    while (file >> param) { params.push_back(param); }
    return params;
}

// ===================================================================================
// Optimized Kernels (Batched)
// ===================================================================================

#define TILE_DIM 16
#define KERNEL_DIM 5
#define IN_TILE_DIM (TILE_DIM + KERNEL_DIM - 1) // 20

/*
 * Batched Conv2D with IF Neuron Fusion
 * Grid.z = Batch_Size * Out_Channels
 * Uses Shared Memory Tiling for Input and Weights
 */
__global__ void batched_conv2d_if_kernel(
    const float* __restrict__ img, 
    const float* __restrict__ w, 
    const float* __restrict__ b,
    float* __restrict__ v, 
    float* __restrict__ spike_out,
    int in_ch, int out_ch, int in_h, int in_w,
    int k, int out_h, int out_w
) {
    __shared__ float s_img[IN_TILE_DIM][IN_TILE_DIM]; 
    __shared__ float s_w[KERNEL_DIM][KERNEL_DIM];

    int tx = threadIdx.x; 
    int ty = threadIdx.y; 

    // Decode blockIdx.z into batch_id and out_channel
    int batch_id = blockIdx.z / out_ch;
    int oc = blockIdx.z % out_ch;

    int ow = blockIdx.x * TILE_DIM + tx; 
    int oh = blockIdx.y * TILE_DIM + ty; 

    int in_x_origin = blockIdx.x * TILE_DIM;
    int in_y_origin = blockIdx.y * TILE_DIM;

    float sum = b[oc];

    // Offsets for global memory
    int img_batch_offset = batch_id * (in_ch * in_h * in_w);
    int w_oc_offset = oc * (in_ch * k * k);

    for (int ic = 0; ic < in_ch; ic++) {
        // 1. Load Input Tile
        int tid = ty * TILE_DIM + tx;
        int i_s = tid;
        int img_ic_offset = img_batch_offset + ic * (in_h * in_w);

        while (i_s < IN_TILE_DIM * IN_TILE_DIM) {
            int sy = i_s / IN_TILE_DIM; 
            int sx = i_s % IN_TILE_DIM; 
            int gx = in_x_origin + sx; 
            int gy = in_y_origin + sy; 

            if (gy < in_h && gx < in_w) {
                s_img[sy][sx] = img[img_ic_offset + gy * in_w + gx];
            } else {
                s_img[sy][sx] = 0.0f; 
            }
            i_s += TILE_DIM * TILE_DIM; 
        }

        // 2. Load Weight Tile
        if (tid < KERNEL_DIM * KERNEL_DIM) {
            int kh = tid / KERNEL_DIM; 
            int kw = tid % KERNEL_DIM; 
            s_w[kh][kw] = w[w_oc_offset + ic * k * k + kh * k + kw];
        }

        __syncthreads();

        // 3. Compute
        if (oh < out_h && ow < out_w) {
            #pragma unroll
            for (int kh = 0; kh < KERNEL_DIM; kh++) {
                #pragma unroll
                for (int kw = 0; kw < KERNEL_DIM; kw++) {
                    sum += s_img[ty + kh][tx + kw] * s_w[kh][kw];
                }
            }
        }
        __syncthreads();
    }

    // 4. IF Logic
    if (oh < out_h && ow < out_w) {
        int out_idx = batch_id * (out_ch * out_h * out_w) + oc * (out_h * out_w) + oh * out_w + ow;
        float vi = v[out_idx] + sum;
        if (vi >= 1.0f) {
            spike_out[out_idx] = 1.0f;
            v[out_idx] = 0.0f; 
        } else {
            spike_out[out_idx] = 0.0f;
            v[out_idx] = vi;
        }
    }
}

/*
 * Batched MaxPool 2x2
 * Grid.z = Batch_Size * Channels
 */
__global__ void batched_maxpool2d_kernel(
    const float* __restrict__ img, 
    float* __restrict__ out,
    int ch, int in_h, int in_w,
    int out_h, int out_w
) {
    int batch_id = blockIdx.z / ch;
    int c = blockIdx.z % ch;
    
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;

    if (oh >= out_h || ow >= out_w) return;

    // Global memory offsets
    int img_offset = batch_id * (ch * in_h * in_w) + c * (in_h * in_w);
    int out_offset = batch_id * (ch * out_h * out_w) + c * (out_h * out_w);

    float m = -1e9f;
    #pragma unroll
    for (int kh = 0; kh < 2; kh++) {
        #pragma unroll
        for (int kw = 0; kw < 2; kw++) {
            int ih = oh * 2 + kh;
            int iw = ow * 2 + kw;
            float val = img[img_offset + ih * in_w + iw];
            m = fmaxf(m, val);
        }
    }
    out[out_offset + oh * out_w + ow] = m;
}

/*
 * Batched FC Layer (Matrix Multiply) + IF Fusion
 * A (Input): [Batch, In_Features]
 * B (Weight): [Out_Features, In_Features] (PyTorch standard layout is Transposed relative to math A*B)
 * Output: [Batch, Out_Features] = A * B^T
 * * Grid: (Ceil(Out/16), Ceil(Batch/16))
 * Block: (16, 16)
 */
__global__ void batched_fc_gemm_if_kernel(
    const float* __restrict__ A, // Input spikes [Batch, In]
    const float* __restrict__ W, // Weights [Out, In]
    const float* __restrict__ B, // Bias [Out]
    float* __restrict__ v,       // Membrane [Batch, Out]
    float* __restrict__ spike_out, // Output [Batch, Out]
    int batch_size, int in_f, int out_f
) {
    // Tile size 16x16
    __shared__ float s_a[16][16];
    __shared__ float s_w[16][16];

    int bx = blockIdx.x; // Block index for Out_Features
    int by = blockIdx.y; // Block index for Batch_Size

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Row index in Output (Batch index)
    int row = by * 16 + ty; 
    // Col index in Output (Out Feature index)
    int col = bx * 16 + tx; 

    float sum = 0.0f;

    // Loop over Input Features (dimension K)
    for (int k = 0; k < in_f; k += 16) {
        // Load tile from A: [Row, k+tx]
        if (row < batch_size && (k + tx) < in_f)
            s_a[ty][tx] = A[row * in_f + k + tx];
        else
            s_a[ty][tx] = 0.0f;

        // Load tile from W: [Col, k+ty] -> Transposed access because W is [Out, In]
        // We want W^T element at (k, col), which is W(col, k)
        // Here we load W[Col, k+ty] into shared mem.
        // Be careful: s_w will store a chunk of W.
        if (col < out_f && (k + ty) < in_f)
            s_w[ty][tx] = W[col * in_f + k + ty];
        else
            s_w[ty][tx] = 0.0f;

        __syncthreads();

        // Compute partial sum for this tile
        // C[row][col] += A[row][k..k+16] * W[col][k..k+16]^T
        // Math: Sum(A[row][k+i] * W[col][k+i])
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            sum += s_a[ty][i] * s_w[i][tx]; // Notice indices
        }
        __syncthreads();
    }

    // IF Logic & Writeback
    if (row < batch_size && col < out_f) {
        sum += B[col]; // Add bias
        
        int idx = row * out_f + col;
        float vi = v[idx] + sum;
        if (vi >= 1.0f) {
            spike_out[idx] = 1.0f;
            v[idx] = 0.0f;
        } else {
            spike_out[idx] = 0.0f;
            v[idx] = vi;
        }
    }
}

/*
 * Batched FC Accumulate (Last Layer)
 * Just accumulates, no spike generation.
 */
__global__ void batched_fc_accum_kernel(
    const float* __restrict__ A, 
    const float* __restrict__ W, 
    const float* __restrict__ B,
    float* __restrict__ acc, // [Batch, Out]
    int batch_size, int in_f, int out_f
) {
    __shared__ float s_a[16][16];
    __shared__ float s_w[16][16];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    int row = by * 16 + ty; // Batch
    int col = bx * 16 + tx; // Out

    float sum = 0.0f;

    for (int k = 0; k < in_f; k += 16) {
        if (row < batch_size && (k + tx) < in_f) s_a[ty][tx] = A[row * in_f + k + tx];
        else s_a[ty][tx] = 0.0f;

        if (col < out_f && (k + ty) < in_f) s_w[ty][tx] = W[col * in_f + k + ty];
        else s_w[ty][tx] = 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) sum += s_a[ty][i] * s_w[i][tx];
        __syncthreads();
    }

    if (row < batch_size && col < out_f) {
        acc[row * out_f + col] += (sum + B[col]);
    }
}


// ===================================================================================
// Batched Inference Function
// ===================================================================================

std::vector<int> scnn_inference_batched(
    const std::vector<std::vector<float>>& images,
    float* d_conv1_w, float* d_conv1_b, float* d_conv2_w, float* d_conv2_b,
    float* d_fc1_w, float* d_fc1_b, float* d_fc2_w, float* d_fc2_b,
    float* d_fc3_w, float* d_fc3_b
) {
    const int T = 8;
    const int BATCH_SIZE = 128; // Adjustable batch size
    const int num_images = images.size();
    
    // Dimensions
    const int img_h = 28, img_w = 28;
    const int conv1_in = 1, conv1_out = 6, k1 = 5, c1_h = 24, c1_w = 24;
    const int p1_h = 12, p1_w = 12;
    const int conv2_in = 6, conv2_out = 16, k2 = 5, c2_h = 8, c2_w = 8;
    const int p2_h = 4, p2_w = 4;
    const int flatten = conv2_out * p2_h * p2_w; // 256
    const int fc1_out = 120, fc2_out = 84, fc3_out = 10;

    // --- 1. Memory Allocation (Workspace) ---
    // Allocate max needed for one batch
    size_t s_img = BATCH_SIZE * img_h * img_w;
    size_t s_s1 = BATCH_SIZE * conv1_out * c1_h * c1_w;
    size_t s_p1 = BATCH_SIZE * conv1_out * p1_h * p1_w;
    size_t s_s2 = BATCH_SIZE * conv2_out * c2_h * c2_w;
    size_t s_x  = BATCH_SIZE * flatten;
    size_t s_fc1 = BATCH_SIZE * fc1_out;
    size_t s_fc2 = BATCH_SIZE * fc2_out;
    size_t s_acc = BATCH_SIZE * fc3_out;

    float *d_img, *d_s1, *d_p1, *d_s2, *d_x, *d_fc1_s, *d_fc2_s, *d_acc;
    float *m_1, *m_2, *m_3, *m_4;

    // Allocate persistent memory for membranes and accumulators
    checkCudaErrors(cudaMalloc(&d_img, s_img * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_s1, s_s1 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_p1, s_p1 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_s2, s_s2 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_x,  s_x * sizeof(float))); // Shared with Pool2 out
    checkCudaErrors(cudaMalloc(&d_fc1_s, s_fc1 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_s, s_fc2 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_acc, s_acc * sizeof(float)));

    checkCudaErrors(cudaMalloc(&m_1, s_s1 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&m_2, s_s2 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&m_3, s_fc1 * sizeof(float)));
    checkCudaErrors(cudaMalloc(&m_4, s_fc2 * sizeof(float)));

    // Pinned memory for batch transfer
    float* h_batch_img;
    float* h_batch_out;
    checkCudaErrors(cudaMallocHost(&h_batch_img, s_img * sizeof(float)));
    checkCudaErrors(cudaMallocHost(&h_batch_out, s_acc * sizeof(float)));

    // Stream
    cudaStream_t stream;
    checkCudaErrors(cudaStreamCreate(&stream));

    std::vector<int> all_preds(num_images);

    // --- 2. Batch Loop ---
    for (int i = 0; i < num_images; i += BATCH_SIZE) {
        int curr_batch = std::min(BATCH_SIZE, num_images - i);

        // Prepare Host Data
        // Ideally utilize multiple streams to overlap this, keeping simple for clarity
        for (int b = 0; b < curr_batch; ++b) {
            std::copy(images[i + b].begin(), images[i + b].end(), h_batch_img + b * img_h * img_w);
        }

        // H2D Copy
        checkCudaErrors(cudaMemcpyAsync(d_img, h_batch_img, curr_batch * img_h * img_w * sizeof(float), cudaMemcpyHostToDevice, stream));

        // Reset States (Membrane & Accumulator)
        checkCudaErrors(cudaMemsetAsync(m_1, 0, curr_batch * conv1_out * c1_h * c1_w * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(m_2, 0, curr_batch * conv2_out * c2_h * c2_w * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(m_3, 0, curr_batch * fc1_out * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(m_4, 0, curr_batch * fc2_out * sizeof(float), stream));
        checkCudaErrors(cudaMemsetAsync(d_acc, 0, curr_batch * fc3_out * sizeof(float), stream));

        // --- Time Steps ---
        for (int t = 0; t < T; ++t) {
            // Layer 1: Conv 1
            dim3 b_c1(TILE_DIM, TILE_DIM);
            dim3 g_c1((c1_w + 15)/16, (c1_h + 15)/16, curr_batch * conv1_out);
            batched_conv2d_if_kernel<<<g_c1, b_c1, 0, stream>>>(d_img, d_conv1_w, d_conv1_b, m_1, d_s1, conv1_in, conv1_out, img_h, img_w, k1, c1_h, c1_w);

            // Layer 2: Pool 1
            dim3 b_p1(16, 16);
            dim3 g_p1((p1_w + 15)/16, (p1_h + 15)/16, curr_batch * conv1_out);
            batched_maxpool2d_kernel<<<g_p1, b_p1, 0, stream>>>(d_s1, d_p1, conv1_out, c1_h, c1_w, p1_h, p1_w);

            // Layer 3: Conv 2
            dim3 b_c2(TILE_DIM, TILE_DIM);
            dim3 g_c2((c2_w + 15)/16, (c2_h + 15)/16, curr_batch * conv2_out);
            batched_conv2d_if_kernel<<<g_c2, b_c2, 0, stream>>>(d_p1, d_conv2_w, d_conv2_b, m_2, d_s2, conv2_in, conv2_out, p1_h, p1_w, k2, c2_h, c2_w);

            // Layer 4: Pool 2 -> Flatten to d_x
            dim3 b_p2(16, 16);
            dim3 g_p2((p2_w + 15)/16, (p2_h + 15)/16, curr_batch * conv2_out);
            batched_maxpool2d_kernel<<<g_p2, b_p2, 0, stream>>>(d_s2, d_x, conv2_out, c2_h, c2_w, p2_h, p2_w);

            // Layer 5: FC1 (GEMM)
            dim3 b_fc(16, 16);
            dim3 g_fc1((fc1_out + 15)/16, (curr_batch + 15)/16);
            batched_fc_gemm_if_kernel<<<g_fc1, b_fc, 0, stream>>>(d_x, d_fc1_w, d_fc1_b, m_3, d_fc1_s, curr_batch, flatten, fc1_out);

            // Layer 6: FC2 (GEMM)
            dim3 g_fc2((fc2_out + 15)/16, (curr_batch + 15)/16);
            batched_fc_gemm_if_kernel<<<g_fc2, b_fc, 0, stream>>>(d_fc1_s, d_fc2_w, d_fc2_b, m_4, d_fc2_s, curr_batch, fc1_out, fc2_out);

            // Layer 7: FC3 (Accumulate)
            dim3 g_fc3((fc3_out + 15)/16, (curr_batch + 15)/16);
            batched_fc_accum_kernel<<<g_fc3, b_fc, 0, stream>>>(d_fc2_s, d_fc3_w, d_fc3_b, d_acc, curr_batch, fc2_out, fc3_out);
        }

        // D2H Copy
        checkCudaErrors(cudaMemcpyAsync(h_batch_out, d_acc, curr_batch * fc3_out * sizeof(float), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));

        // Process Results
        for (int b = 0; b < curr_batch; ++b) {
            float* logits = h_batch_out + b * fc3_out;
            int pred = std::distance(logits, std::max_element(logits, logits + fc3_out));
            all_preds[i + b] = pred;
        }
    }

    // Cleanup
    cudaFree(d_img); cudaFree(d_s1); cudaFree(d_p1); cudaFree(d_s2);
    cudaFree(d_x); cudaFree(d_fc1_s); cudaFree(d_fc2_s); cudaFree(d_acc);
    cudaFree(m_1); cudaFree(m_2); cudaFree(m_3); cudaFree(m_4);
    cudaFreeHost(h_batch_img); cudaFreeHost(h_batch_out);
    cudaStreamDestroy(stream);

    return all_preds;
}


// ===================================================================================
// MAIN FUNCTION
// ===================================================================================

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_model_and_data_dir>" << std::endl;
        return 1;
    }
    std::string dir = argv[1];
    
    // Load test data
    auto images = read_mnist_images(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-images-idx3-ubyte");
    auto labels = read_mnist_labels(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-labels-idx1-ubyte");
    if (images.empty() || labels.empty()) return 1;

    // Load model parameters
    auto conv1_w = read_param(dir + "/conv1.weight.txt");
    auto conv1_b = read_param(dir + "/conv1.bias.txt");
    auto conv2_w = read_param(dir + "/conv2.weight.txt");
    auto conv2_b = read_param(dir + "/conv2.bias.txt");
    auto fc1_w = read_param(dir + "/fc1.weight.txt");
    auto fc1_b = read_param(dir + "/fc1.bias.txt");
    auto fc2_w = read_param(dir + "/fc2.weight.txt");
    auto fc2_b = read_param(dir + "/fc2.bias.txt");
    auto fc3_w = read_param(dir + "/fc3.weight.txt");
    auto fc3_b = read_param(dir + "/fc3.bias.txt");
    
    std::cout<<"dir: "<<dir<<std::endl;

    // --- GPU Allocations ---
    float *d_conv1_w, *d_conv1_b, *d_conv2_w, *d_conv2_b;
    float *d_fc1_w, *d_fc1_b, *d_fc2_w, *d_fc2_b, *d_fc3_w, *d_fc3_b;

    checkCudaErrors(cudaMalloc(&d_conv1_w, conv1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv1_b, conv1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_w, conv2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_b, conv2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_w,   fc1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_b,   fc1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_w,   fc2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_b,   fc2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_w,   fc3_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_b,   fc3_b.size() * sizeof(float)));

    checkCudaErrors(cudaMemcpy(d_conv1_w, conv1_w.data(), conv1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv1_b, conv1_b.data(), conv1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_w, conv2_w.data(), conv2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_b, conv2_b.data(), conv2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_w, fc1_w.data(), fc1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_b, fc1_b.data(), fc1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_w, fc2_w.data(), fc2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_b, fc2_b.data(), fc2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_w, fc3_w.data(), fc3_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_b, fc3_b.data(), fc3_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto start = std::chrono::high_resolution_clock::now();

    // --- Inference ---
    std::vector<int> predictions = scnn_inference_batched(images,
        d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b,
        d_fc1_w, d_fc1_b, d_fc2_w, d_fc2_b, d_fc3_w, d_fc3_b
    );

    checkCudaErrors(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    checkCudaErrors(cudaFree(d_conv1_w));
    checkCudaErrors(cudaFree(d_conv1_b));
    checkCudaErrors(cudaFree(d_conv2_w));
    checkCudaErrors(cudaFree(d_conv2_b));
    checkCudaErrors(cudaFree(d_fc1_w));
    checkCudaErrors(cudaFree(d_fc1_b));
    checkCudaErrors(cudaFree(d_fc2_w));
    checkCudaErrors(cudaFree(d_fc2_b));
    checkCudaErrors(cudaFree(d_fc3_w));
    checkCudaErrors(cudaFree(d_fc3_b));
    
    int correct = 0;
    for (size_t i = 0; i < labels.size(); ++i)
        if (predictions[i] == labels[i]) correct++;

    double accuracy = (double)correct / labels.size();
    
    std::cout << std::fixed << std::setprecision(4)
              << diff.count() << ":" << accuracy << std::endl;
    
    return 0;
    //gemini
}

#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda/pipeline>

/*
 * PIPELINE PATTERN DEMONSTRATION with CUDA Pipeline Primitives
 * 
 * This kernel shows a 4-stage pipeline pattern using async memcpy:
 * Stage 1: Async copy A[tid] to shared memory
 * Stage 2: Async copy B[tid] to shared memory
 * Stage 3: Compute: reg = A[i] * 2 + B[i]
 * Stage 4: Conditional: if (tid % 2 == 0) multiply by 0.5, then store
 * 
 * Even threads (tid % 2 == 0) create a pipeline "bubble" by doing extra work
 * 
 * EQUATIONS USED:
 * 
 * 1. CPI (Cycles Per Instruction) = Total Cycles / Total Instructions
 *    - Total Cycles = end_time - start_time (from clock64())
 *    - Total Instructions = N threads × 5 operations (load, mul, add, store, conditional)
 *    - Lower CPI is better (means fewer cycles per instruction)
 * 
 * 2. Cycle Time = 1 / GPU Clock Frequency (seconds per cycle)
 *    - Obtained from cudaDeviceProp.clockRate (in kHz)
 *    - Example: 1.5 GHz clock → cycle time = 0.667 nanoseconds
 * 
 * 3. Execution Time = Total Cycles × Cycle Time (seconds)
 *    - Also measured directly with cudaEvent timing
 * 
 * LAUNCH CONFIGURATION:
 *    threadsPerBlock = 256 (8 warps per block)
 *    blocksPerGrid = (N + 255) / 256 (ceiling division to cover all N elements)
 */

__global__ void pipeline_pattern_kernel(float* A, float* B, float* C, int N,
                                         unsigned long long* start_time,
                                         unsigned long long* end_time) {
    __shared__ float shared_A[256];
    __shared__ float shared_B[256];
    __shared__ float shared_temp[256];
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = threadIdx.x;
    
    // First thread records start time
    if (tid == 0) {
        start_time[0] = clock64();
    }
    
    if (tid < N) {
        // Create pipeline for this thread
        auto pipeline = cuda::make_pipeline();
        
        // ============ STAGE 1: Async Load A[tid] ============
        pipeline.producer_acquire();
        cuda::memcpy_async(&shared_A[idx], &A[tid], sizeof(float), pipeline);
        pipeline.producer_commit();
        pipeline.consumer_wait();
        pipeline.consumer_release();
        
        // ============ STAGE 2: Async Load B[tid] ============
        pipeline.producer_acquire();
        cuda::memcpy_async(&shared_B[idx], &B[tid], sizeof(float), pipeline);
        pipeline.producer_commit();
        pipeline.consumer_wait();
        pipeline.consumer_release();
        
        // ============ STAGE 3: Compute 2A + B ============
        float reg1 = shared_A[idx];
        float reg2 = reg1 * 2.0f;
        float reg3 = reg2 + shared_B[idx];
        
        // ============ STAGE 4: Conditional and Store ============
        // Pipeline bubble: even threads do extra work (simulates pipeline stall)
        if (tid % 2 == 0) {
            reg3 = reg3 * 0.5f;
        }
        C[tid] = reg3;
    }
    
    // First thread records end time
    if (tid == 0) {
        end_time[0] = clock64();
    }
}

int main() {
    // Problem size
    int N = 1024;
    int size = N * sizeof(float);
    
    // Get GPU clock frequency for cycle time calculation
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    float gpu_ghz = prop.clockRate / 1e6;  // Convert kHz to GHz
    float cycle_time_ns = (1.0f / gpu_ghz);  // nanoseconds per cycle
    
    printf("========================================\n");
    printf("PIPELINE PATTERN ANALYSIS (with async memcpy)\n");
    printf("========================================\n\n");
    
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("GPU Clock: %.2f GHz\n", gpu_ghz);
    printf("Cycle Time: %.3f ns\n\n", cycle_time_ns);
    
    // Allocate host memory
    float *h_A = (float*)malloc(size);
    float *h_B = (float*)malloc(size);
    float *h_C = (float*)malloc(size);
    unsigned long long *h_start = (unsigned long long*)malloc(sizeof(unsigned long long));
    unsigned long long *h_end = (unsigned long long*)malloc(sizeof(unsigned long long));
    
    // Initialize data: A[i] = i, B[i] = i * 2
    for(int i = 0; i < N; i++) {
        h_A[i] = i * 1.0f;
        h_B[i] = i * 2.0f;
    }
    
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    unsigned long long *d_start, *d_end;
    
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_start, sizeof(unsigned long long));
    cudaMalloc(&d_end, sizeof(unsigned long long));
    
    // Copy data to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    
    // Launch configuration
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    printf("Launch Configuration:\n");
    printf("  N = %d elements\n", N);
    printf("  threadsPerBlock = %d\n", threadsPerBlock);
    printf("  blocksPerGrid = (%d + %d - 1) / %d = %d blocks\n\n", 
           N, threadsPerBlock, threadsPerBlock, blocksPerGrid);
    
    printf("Pipeline Stages:\n");
    printf("  Stage 1: Async copy A[i] to shared memory\n");
    printf("  Stage 2: Async copy B[i] to shared memory\n");
    printf("  Stage 3: Compute 2A + B\n");
    printf("  Stage 4: Conditional (tid%%2==0 ? *0.5) and store\n\n");
    
    // Warm-up run
    pipeline_pattern_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N, d_start, d_end);
    cudaDeviceSynchronize();
    
    // Timed run with CUDA events
    cudaEvent_t start_event, stop_event;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);
    
    cudaEventRecord(start_event);
    pipeline_pattern_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N, d_start, d_end);
    cudaEventRecord(stop_event);
    cudaEventSynchronize(stop_event);
    
    // Get execution time in milliseconds
    float execution_time_ms = 0;
    cudaEventElapsedTime(&execution_time_ms, start_event, stop_event);
    
    // Copy results back
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_start, d_start, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_end, d_end, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    
    // Calculate total cycles
    unsigned long long total_cycles = h_end[0] - h_start[0];
    
    // Calculate total instructions
    // Each thread executes: load A, load B, mul, add, store, and conditional (50% threads)
    unsigned long long total_instructions = N * 5;  // load A, load B, mul, add, store
    total_instructions += N / 2;  // conditional multiply for even threads
    
    // Calculate CPI (Cycles Per Instruction)
    float cpi = (float)total_cycles / total_instructions;
    
    // Calculate execution time from cycles (verification)
    float execution_time_from_cycles_ns = total_cycles * cycle_time_ns;
    float execution_time_from_cycles_ms = execution_time_from_cycles_ns / 1e6;
    
    printf("RESULTS (first 8 elements):\n");
    printf("+-------+---------+---------+---------+\n");
    printf("| Index | A[i]    | B[i]    | Result  |\n");
    printf("+-------+---------+---------+---------+\n");
    for(int i = 0; i < 8; i++) {
        printf("| %5d | %7.1f | %7.1f | %7.1f |\n", i, h_A[i], h_B[i], h_C[i]);
    }
    printf("+-------+---------+---------+---------+\n\n");
    
    // Verification
    printf("VERIFICATION (first 5 calculations):\n");
    for(int i = 0; i < 5; i++) {
        float expected = (h_A[i] * 2.0f + h_B[i]);
        if (i % 2 == 0) expected = expected * 0.5f;
        printf("  C[%d] = %.1f (expected %.1f) %s\n", 
               i, h_C[i], expected, (h_C[i] == expected) ? "✓" : "✗");
    }
    printf("\n");
    
    printf("PERFORMANCE METRICS:\n");
    printf("========================================\n");
    printf("Total Instructions:       %llu\n", total_instructions);
    printf("Total Cycles:             %llu\n", total_cycles);
    printf("CPI (Cycles Per Instruction): %.2f\n", cpi);
    printf("\n");
    printf("Cycle Time:               %.3f ns\n", cycle_time_ns);
    printf("Execution Time (measured): %.3f ms\n", execution_time_ms);
    printf("Execution Time (from cycles): %.3f ms\n", execution_time_from_cycles_ms);
    printf("========================================\n");
    
    // Cleanup
    free(h_A); free(h_B); free(h_C); free(h_start); free(h_end);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFree(d_start); cudaFree(d_end);
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    
    return 0;
}
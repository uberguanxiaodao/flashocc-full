#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    int deviceCount = 0;
    cudaError_t error_id = cudaGetDeviceCount(&deviceCount);

    if (error_id != cudaSuccess) {
        printf("CRITICAL FAILURE: cudaGetDeviceCount returned %d\n", (int)error_id);
        printf("Error String: %s\n", cudaGetErrorString(error_id));
        return 1;
    }

    if (deviceCount == 0) {
        printf("Result: 0 Devices found.\n");
    } else {
        printf("Result: SUCCESS! Found %d Device(s).\n", deviceCount);
    }
    return 0;
}

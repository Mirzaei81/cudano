#include <cuda_runtime.h>
#include <chrono>
using namespace std::chrono;

#define RAND_RANGE 256
 
__global__ void sum(const float* input, float* output, int N){
    int idx = threadIdx.x+blockDim.x*blockIdx.x;
    extern __shared__  float shared_partial_sum[];
    if(idx<N){
        shared_partial_sum[threadIdx.x] =input[idx];
    }else{
        shared_partial_sum[threadIdx.x] =0;
    }
    __syncthreads();
    int s = blockDim.x/2;
    while (s!=0){
        if (threadIdx.x<s){
            shared_partial_sum[threadIdx.x]
            +=shared_partial_sum[threadIdx.x+s];
        }
        s/=2;
        __syncthreads();
    }
    if(threadIdx.x==0){
        atomicAdd(output,shared_partial_sum[0]);
    }
}
void initArray(float* arr,int length){
    for(int i=0;i<length;i++){
        arr[i] = (float)(rand() % (RAND_RANGE + 1));
    }

}
float serialSum(float* arr,int size){
    float s =0;
    for(int i=0;i<size;i++){
        s+=arr[i];
    }
    return s;
}

int main(){
     int vectorLength =(1<<16)-1;
    float *input = nullptr;
    float *output = 0;
    cudaMallocManaged(&input,vectorLength*sizeof(float));
    cudaMallocManaged(&output,sizeof(float));
    *output = 0.0f;
    initArray(input,vectorLength);
    int threads= 256;
    int blocks = (vectorLength + threads-1)/threads;
    // cudaMemPrefetchAsync(input,sizeof(float)*vectorLength,0,0);
    auto  start =std::chrono::steady_clock::now();
    sum<<<blocks, threads,threads*sizeof(float)>>>(input,output,vectorLength);
    cudaDeviceSynchronize();
    printf("device time %.3f\n",duration<double, std::milli>(steady_clock::now()-start).count());
    start = std::chrono::steady_clock::now();
    float realSum = serialSum(input,vectorLength);
    printf("host time %.3f\n",duration<double, std::milli>(steady_clock::now()-start).count());
    start =  std::chrono::steady_clock::now();
    if(*output==realSum){
      printf("Explicit Memory: CPU and GPU answers match output : %.0f, output: %.0f\n",*output,realSum);
    }else{
      printf("Explicit Memory: Error - CPU and GPU answers to not match output : %.0f, output: %.0f\n",*output,realSum);

    }
    cudaFree(input);
    cudaFree(output);

}

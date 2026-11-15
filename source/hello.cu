#include <iostream>
#include <cuda_runtime.h>

__global__  void cuda_hello(){
    printf("Hello world from gpu\n");
}
int main(int argc,char** argv){
    cuda_hello<<<1,1>>>();
    return 0;
}

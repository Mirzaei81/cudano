#include "utils.h"
#include "cstdlib"
#include "stdio.h"
#include "cassert"
void Utils::initArray(float* arr,int length){
    assert(arr!=nullptr);
    for(int i=0;i<length;i++){
        arr[i] = (float)(rand() % (RAND_RANGE + 1));
    }
}

void Utils::printArray(float* arr,int length){
    assert(arr!=nullptr);
    printf("[");
    for(int i=0;i<length;i++){
        if(i==length-1){
            printf("%0.1f",arr[i]);
        }else{
            printf("%0.1f,",arr[i]);

        }
    }
    printf("]");

}

void Utils::printArray(float* arr,int rows,int cols){
    printf("[\n");
    for(int i=0;i<rows;i++){
        for(int j =0;j<cols;j++){
          if (j == cols - 1) {
            printf("%0.1f", arr[i*cols+j]);
          } else {
            printf("%0.1f,", arr[i*cols+j]);
          }

        }
        printf("\n");
    }
    printf("]\n");

}
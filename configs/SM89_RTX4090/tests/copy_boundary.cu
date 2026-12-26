// Probe fully and partially initialized sectors with distinct allocations.
#include <cuda_runtime.h>
#include <cstdio>
#define OK(expr) do { auto rc=(expr); if(rc!=cudaSuccess) { \
  fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(rc)); return 1; } } while(0)

__global__ void read_range(const unsigned *in, unsigned *out, int n) {
  int i = threadIdx.x;
  if (i < n) out[i] = in[i] ^ 37U;
}

int main() {
  const int cases[][2] = {{0,8},{0,9},{0,15},{0,16},{0,17},{0,31},{0,32},
                         {0,33},{0,127},{0,128},{1,7},{1,8},{1,15},{1,16},
                         {3,37},{5,64},{0,1},{0,4},{0,63},{0,65}};
  unsigned *in,*out,host[128],back[128];
  OK(cudaMalloc(&in, sizeof(cases)/sizeof(cases[0])*4096));
  OK(cudaMalloc(&out, sizeof(back)));
  for (int i=0;i<128;i++) host[i]=i*19+3;
  int k=0;
  for (auto &c:cases) {
    auto p=in+(k++)*1024+c[0];
    int n=c[1];
    OK(cudaMemcpy(p,host,n*sizeof(unsigned),cudaMemcpyHostToDevice));
    read_range<<<1,128>>>(p,out,n);
    OK(cudaGetLastError());
    OK(cudaMemcpy(back,out,n*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for(int i=0;i<n;i++) if(back[i]!=(host[i]^37U)) return 2;
    printf("%d offset=%d bytes=%d\n",k,4*c[0],4*n);
  }
  OK(cudaFree(out));
  OK(cudaFree(in));
  puts("PASSED");
}

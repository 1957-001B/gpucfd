#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(err));exit(3);}}while(0)
using std::vector;
__constant__ float K[19],U0[19];
__device__ inline float drive(int tag,float v,float ramp){return tag==6||tag==8||tag==13||tag==16?-K[tag]*v*fabsf(v):K[tag]*ramp*(ramp-v*U0[tag]);}
#include "pilot.cuh"
// a is downstream (Y), b across (X), c up (Z). Only Y periodic; X,Z halfway walls.
__global__ void links(int N,int X,int Z,int Y,const unsigned char* tags,unsigned* map){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N||!tags[i])return;
 int x=i%X,z=i/X%Z,y=i/(X*Z);unsigned bits=0;
 for(int j=0;j<27;j++){
 int xx=x-(j/3%3-1),zz=z-(j%3-1),yy=y-(j/9-1);if(yy<0)yy+=Y;else if(yy>=Y)yy-=Y;
 if(unsigned(xx)<X&&unsigned(zz)<Z&&tags[xx+X*(zz+Z*yy)])bits|=1u<<j;
 }map[i]=bits;
}
template<bool save> __global__ void pull(int N,int X,int Z,const unsigned* __restrict__ map,const float* __restrict__ src,float* __restrict__ dst,float4* field){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;unsigned bits=map[i];if(!bits)return;
 int plane=X*Z,prev=(i<plane?N:0)-plane,next=plane-(i>=N-plane?N:0);float r=0,u=0,v=0,w=0;
 #pragma unroll
 for(int j=0;j<27;j++){
 int a=j/9-1,b=j/3%3-1,c=j%3-1;int k=i+(a==1?prev:(a==-1?next:0))-b-X*c;
 float f=src[(bits&(1u<<j))?(k+j*1ULL*N):(i+(26-j)*1ULL*N)];dst[i+j*1ULL*N]=f;
 if(save){r+=f;u+=a*f;v+=b*f;w+=c*f;}}
 if(save)field[i]=make_float4(u/(1+r),v/(1+r),w/(1+r),r);
}
template<class T> T* alloc(size_t n){T* p;CK(cudaMalloc(&p,n*sizeof(T)));CK(cudaMemset(p,0,n*sizeof(T)));return p;}
// Each thread accumulates in double; warp tree for maxima and density. Per-tag sums are block-local.
struct Stats { double sum,peak,vel2,q[19]; int bad; };
__global__ void summarize(const float4* __restrict__ fld,const unsigned char* __restrict__ tag,int n,Stats* stats){
 __shared__ double q[19],sums[8],peaks[8],speeds[8]; __shared__ int bad;
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 if(tid<19)q[tid]=0;if(!tid)bad=0;__syncthreads();
 double sum=0,peak=0,speed=0;
 for(int idx=blockIdx.x*256+tid;idx<n;idx+=gridDim.x*256){
  int code=tag[idx];if(!code)continue;float4 a=fld[idx];
  float vv=__fadd_rn(__fadd_rn(__fmul_rn(a.x,a.x),__fmul_rn(a.y,a.y)),__fmul_rn(a.z,a.z));
  if(!isfinite(vv)||!isfinite(a.w)){atomicExch(&bad,1);continue;}
  sum+=a.w;peak=fmax(peak,fabs(double(a.w)));speed=fmax(speed,double(vv));
  if(code==2||code==4||code==6||code==7||code==8||code==10||code==12||code==13||code==15||code==16)atomicAdd(q+code,double((code==15||code==16)?a.y:a.x));
 }
 for(int dist=16;dist;dist>>=1){sum+=__shfl_down_sync(0xffffffff,sum,dist);peak=fmax(peak,__shfl_down_sync(0xffffffff,peak,dist));speed=fmax(speed,__shfl_down_sync(0xffffffff,speed,dist));}
 if(!lane){sums[warp]=sum;peaks[warp]=peak;speeds[warp]=speed;}__syncthreads();
 Stats* result=stats+blockIdx.x;
 if(!tid){double ds=0,dp=0,dv=0;for(int j=0;j<8;j++){ds+=sums[j];dp=fmax(dp,peaks[j]);dv=fmax(dv,speeds[j]);}result->sum=ds;result->peak=dp;result->vel2=dv;result->bad=bad;}
 if(tid<19)result->q[tid]=q[tid];
}

int main(int argc,char** argv){if(argc!=12)return 2;int X=atoi(argv[1]),Z=atoi(argv[2]),Y=atoi(argv[3]),N=X*Z*Y;double h=atof(argv[4])*.001,C=atof(argv[5]),nu=atof(argv[6]),duration=atof(argv[7]),speed=atof(argv[8]),fin=atof(argv[9]);if(X<=0||Y<=0||Z<=0||N<=0||(N>13000000&&!(X==400&&Z==160&&Y==448&&N==28672000&&fabs(h-.0015)<1e-12))||h<=0||C<60||nu<=0||duration<=0||speed<0||speed>1||fin<0)return 2;
 vector<unsigned char> t(N);FILE* in=fopen("mask.bin","rb");if(!in||fread(t.data(),1,N,in)!=size_t(N)||getc(in)!=EOF)return 2;fclose(in);
 float k[19]={},u0[19]={};int count[19]={},planes[19]={};for(int y=0;y<Y;y++){bool seen[19]={};for(int i=y*X*Z;i<(y+1)*X*Z;i++){if(t[i]>18)return 2;count[t[i]]++;seen[t[i]]=true;}for(int j=0;j<19;j++)planes[j]+=seen[j];}
 for(int j=1;j<=10;j++)if(!count[j])return 2;
 for(int j:{12,13,15,16})if(!count[j])return 2;
 planes[15]=planes[16]=0;for(int x=0;x<X;x++){bool a=false,b=false;for(int i=x;i<N;i+=X){a|=t[i]==15;b|=t[i]==16;}planes[15]+=a;planes[16]+=b;}
 const double rho=1.2,dt=h/C;auto fan=[&](int j,double p,double q,int n,int series){double area=count[j]*h*h/planes[j];k[j]=p*9.80665*series/(rho*C*C*planes[j]);u0[j]=C*area/(q*.00047194745*n);};fan(2,2.34,60.09,2,2);fan(4,2.08,82.52,1,1);fan(7,2.08,82.52,1,1);fan(10,2.37,32.67,2,1);
 for(int j:{6,8}){double area=count[j]*h*h/planes[j];k[j]=fin*pow(area/.025,2)/(rho*planes[j]);}
 fan(12,2.34,60.09,1,2);fan(15,2.28,46.44,1,1);
 for(int j:{13,16}){double area=count[j]*h*h/planes[j];double head=atof(argv[j==13?11:10]);if(!(head>=0&&head<=100))return 2;k[j]=head*pow(area/(j==13?.020:.0104552),2)/(rho*planes[j]);}
 CK(cudaMemcpyToSymbol(K,k,sizeof k));CK(cudaMemcpyToSymbol(U0,u0,sizeof u0));auto tags=alloc<unsigned char>(N);CK(cudaMemcpy(tags,t.data(),N,cudaMemcpyHostToDevice));float* f=alloc<float>(27LL*N);float* g=alloc<float>(27LL*N);auto fld=alloc<float4>(N);vector<float4> host(N);auto map=alloc<unsigned>(N);links<<<(N+127)/128,128>>>(N,X,Z,Y,tags,map);CK(cudaGetLastError());CK(cudaDeviceSynchronize());constexpr int blocks=2048;auto parts=alloc<Stats>(blocks);vector<Stats> diag(blocks);
 int steps=ceil(duration/dt),stride=std::max(1,int(round(.001/dt)));float tau=.5+3*nu/(C*h);auto start=std::chrono::steady_clock::now();FILE* hist=fopen("history.csv","wx");if(!hist)return 2;fprintf(hist,"step,time,wall,drift,maxrho,mach,qA12,qRemote,qFin1,qMiddle,qFin2,qRear,qLeft,qBoard,qGPU,qCore\n");
 for(int s=1;s<=steps;s++){
 bool sample=s%stride==0||s==steps||s==1;float ramp=speed*(.5-.5*cos(3.141592653589793*std::min(1.,s*dt/.08)));
 collide27<float,float><<<(N+127)/128,128>>>(f,g,N,tau,tags,ramp);CK(cudaGetLastError());if(sample)pull<true><<<(N+127)/128,128>>>(N,X,Z,map,g,f,fld);else pull<false><<<(N+127)/128,128>>>(N,X,Z,map,g,f,fld);CK(cudaGetLastError());if(!sample)continue;
 summarize<<<blocks,256>>>(fld,tags,N,parts);CK(cudaGetLastError());CK(cudaMemcpy(diag.data(),parts,sizeof(Stats)*blocks,cudaMemcpyDeviceToHost));
 double sum=0,dr=0,m=0,Q[19]={};for(const auto &st:diag){if(st.bad)return 4;sum+=st.sum;dr=std::max(dr,st.peak);m=std::max(m,sqrt(3.*st.vel2));for(int j=0;j<19;j++)Q[j]+=st.q[j];}
 if(s==steps)CK(cudaMemcpy(host.data(),fld,sizeof(float4)*N,cudaMemcpyDeviceToHost));
 double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();fprintf(hist,"%d,%.12g,%.9g,%.12g,%.12g,%.12g",s,s*dt,wall,sum/(N-count[0]),dr,m);for(int j:{2,4,6,7,8,10,12,13,15,16})fprintf(hist,",%.10g",Q[j]*C*h*h*1000/planes[j]);fprintf(hist,"\n");fflush(hist);if(dr>.04||m>.22||fabs(sum/(N-count[0]))>1e-6||wall>(N==28672000?1800:1000))return 4;
 }
 fclose(hist);FILE* out=fopen("last.bin","wbx");if(!out||fwrite(host.data(),sizeof(float4),N,out)!=size_t(N))return 5;return fclose(out);
}

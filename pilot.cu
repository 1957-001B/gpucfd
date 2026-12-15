#include "partition.h"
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
__global__ void pull(int N,int X,int Z,int Y,const unsigned char* tags,const float* src,float* dst,float4* field,bool save){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N||tags[i]==0)return;int x=i%X,z=i/X%Z,y=i/(X*Z);float r=0,u=0,v=0,w=0;
 #pragma unroll
 for(int j=0;j<27;j++){
 int a=j/9-1,b=j/3%3-1,c=j%3-1,xx=x-b,zz=z-c,yy=y-a;if(yy<0)yy+=Y;else if(yy>=Y)yy-=Y;
 int k=xx+X*(zz+Z*yy);float f=(unsigned(xx)<X&&unsigned(zz)<Z&&tags[k])?src[k+j*1ULL*N]:src[i+(26-j)*1ULL*N];dst[i+j*1ULL*N]=f;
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

__global__ void links(int N,int X,int Z,int Y,const unsigned char* tags,unsigned* map){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N||!tags[i])return;
 int x=i%X,z=i/X%Z,y=i/(X*Z);unsigned bits=0;
 for(int j=0;j<27;j++){
 int xx=x-(j/3%3-1),zz=z-(j%3-1),yy=y-(j/9-1);if(yy<0)yy+=Y;else if(yy>=Y)yy-=Y;
 if(unsigned(xx)<X&&unsigned(zz)<Z&&tags[xx+X*(zz+Z*yy)])bits|=1u<<j;
 }map[i]=bits;
}
template<class S,class T,bool save,bool direct,bool passive,bool local> __global__ void __launch_bounds__(64, ((direct || local) ? 6 : 4)) fused(int N,int nx,int nz,int ny,const unsigned char* tags,S* src,float4* field,T tau,float ramp,const unsigned* map,const int* work,int count){
 int slot=blockIdx.x*blockDim.x+threadIdx.x;constexpr int lanes=16;if(slot/lanes>=count)return;int i=work[slot/lanes]+(slot%lanes);if(i>=N||!tags[i])return;
 unsigned bits=map[i];int plane=nx*nz,prev=(i<plane?N:0)-plane,next=plane-(i>=N-plane?N:0);S localIn[27],corner[8];
 unsigned long long loc[27];
 #pragma unroll
 for(int j=0;j<27;j++){
 int idx=i+(j<9?next:(j>=18?prev:0))-(j/3%3-1)-nx*(j%3-1);
 if(direct)idx=i-(j/9-1)*plane-(j/3%3-1)-nx*(j%3-1);
 loc[j]=local?(i+(26-j)*1ULL*N):((direct||(bits&(1u<<j)))?(idx+j*1ULL*N):(i+(26-j)*1ULL*N));
 localIn[j]=src[loc[j]];}
 T dr=0,u=0,v=0,w=0;

 #pragma unroll
 for(int j=0;j<27;j++){T f=localIn[j];dr+=f;if(j==8)u=-dr;else if(j>=18)u+=f;if(j==2)v=-dr;else if(j>=3&&(j/3%3-1)!=0)v+=((j/3%3-1)>0?f:-f);if((j%3-1)!=0) w+=((j%3-1)>0?f:-f);}
 if(save)field[i]=make_float4(u/(1+dr),v/(1+dr),w/(1+dr),dr);
 T rho=1+dr;u/=rho;v/=rho;w/=rho;
 bool lateral=(tags[i]==15||tags[i]==16);T force=passive?T(0):drive(tags[i],lateral?v:u,ramp);
 T xx=-dr/3-rho*u*u, yy=-dr/3-rho*v*v, zz=-dr/3-rho*w*w,xy=-rho*u*v,xz=-rho*u*w,shearYZ=-rho*v*w;

 #pragma unroll
 for(int j=0;j<27;j++){int a=j/9-1,b=j/3%3-1,c=j%3-1;T f=localIn[j];if(a*a!=0) xx+=(a*a>0?f:-f);if(b*b!=0) yy+=(b*b>0?f:-f);if(c*c!=0) zz+=(c*c>0?f:-f);if(a*b!=0) xy+=(a*b>0?f:-f);if(a*c!=0) xz+=(a*c>0?f:-f);if(b*c!=0) shearYZ+=(b*c>0?f:-f);}
 const T subgrid=T(0.16);
 T norm=sqrtf(2*(xx*xx+yy*yy+zz*zz+2*(xy*xy+xz*xz+shearYZ*shearYZ)));
 tau=T(.5)*(tau+sqrtf(tau*tau+18*subgrid*subgrid*norm/rho));

#ifndef CORRECT
#error Requires conservation correction
#endif
 double e0=0,ex=0,ey=0,ez=0,den=1;
 #pragma unroll
 for(int j=0;j<27;j++){
  int a=j/9-1,b=j/3%3-1,c=j%3-1;
  T wx=factor27(a,T(0)),wy=factor27(b,T(0)),wz=factor27(c,T(0));
  T dx=a?(u*u+a*u)/2:-u*u,dy=b?(v*v+b*v)/2:-v*v,dz=c?(w*w+c*w)/2:-w*w;
  T yz=(wy+dy)*(wz+dz);T eq=dr*wx*wy*wz+rho*(dx*yz+wx*(dy*(wz+dz)+wy*dz));
  T delta=passive?T(0):rho*yz*force*(a?(2*u+force+a)/2:-(2*u+force));
  if(!passive&&lateral)delta=rho*(wx+dx)*(wz+dz)*force*(b?(2*v+force+b)/2:-(2*v+force));
  T f=localIn[j];T X=wx+dx,Y=wy+dy,Z=wz+dz;
  T A=3*a*a-2,B=3*b*b-2,C=3*c*c-2;
  T X1=T(.5)*a+A*u,Y1=T(.5)*b+B*v,Z1=T(.5)*c+C*w;
  T rec=T(.5)*(xx*A*Y*Z+yy*B*X*Z+zz*C*X*Y)+xy*X1*Y1*Z+xz*X1*Z1*Y+shearYZ*Y1*Z1*X;
  S rounded=S(eq+delta+(1-1/tau)*T(.5)*(f-eq+rec));
  double prior=f,diff=prior-double(rounded);if(!passive)den+=prior;
  e0+=diff;if(j==8)ex=-e0;else if(j>=18)ex+=diff;if(j==2)ey=-e0;else if(j>=3&&b!=0)ey+=(b>0?diff:-diff);if(c!=0) ez+=(c>0?diff:-diff);
  if(a&&b&&c)corner[(a+1)*2+(b+1)+(c+1)/2]=rounded;
  else src[loc[26-j]]=rounded;
 }
 if(!passive){if(lateral)ey+=den*double(force);else ex+=den*double(force);}
 #pragma unroll
 for(int k=0;k<8;k++){
  int a=(k>>2)*2-1,b=((k>>1)&1)*2-1,c=(k&1)*2-1;
  int j=(a+1)*9+(b+1)*3+c+1;
  src[loc[26-j]]=S(__fma_rn(0.125,e0+(a>0?ex:-ex)+(b>0?ey:-ey)+(c>0?ez:-ez),double(corner[k])));
 }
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
 CK(cudaMemcpyToSymbol(K,k,sizeof k));CK(cudaMemcpyToSymbol(U0,u0,sizeof u0));auto tags=alloc<unsigned char>(N);CK(cudaMemcpy(tags,t.data(),N,cudaMemcpyHostToDevice));float* g=alloc<float>(27LL*N);auto fld=alloc<float4>(N);vector<float4> host(N);constexpr int blocks=2048;auto parts=alloc<Stats>(blocks);vector<Stats> diag(blocks);
 auto map=alloc<unsigned>(N);links<<<(N+127)/128,128>>>(N,X,Z,Y,tags,map);CK(cudaGetLastError());CK(cudaDeviceSynchronize());
 vector<unsigned> linkHost(N);CK(cudaMemcpy(linkHost.data(),map,N*sizeof(unsigned),cudaMemcpyDeviceToHost));
 Work w=partition(t.data(),linkHost.data(),N,X*Z,k);
 int n_direct=int(w.direct.size());auto dev_direct=alloc<int>(std::max(1,n_direct));if(n_direct)CK(cudaMemcpy(dev_direct,w.direct.data(),n_direct*sizeof(int),cudaMemcpyHostToDevice));
 int n_edge=int(w.edge.size());auto dev_edge=alloc<int>(std::max(1,n_edge));if(n_edge)CK(cudaMemcpy(dev_edge,w.edge.data(),n_edge*sizeof(int),cudaMemcpyHostToDevice));
 int n_freeDirect=int(w.freeDirect.size());auto dev_freeDirect=alloc<int>(std::max(1,n_freeDirect));if(n_freeDirect)CK(cudaMemcpy(dev_freeDirect,w.freeDirect.data(),n_freeDirect*sizeof(int),cudaMemcpyHostToDevice));
 int n_freeEdge=int(w.freeEdge.size());auto dev_freeEdge=alloc<int>(std::max(1,n_freeEdge));if(n_freeEdge)CK(cudaMemcpy(dev_freeEdge,w.freeEdge.data(),n_freeEdge*sizeof(int),cudaMemcpyHostToDevice));
 Work lw=localgroups(t.data(),linkHost.data(),N,X*Z,k);
 int ln_direct=int(lw.direct.size());auto locdev_direct=alloc<int>(std::max(1,ln_direct));if(ln_direct)CK(cudaMemcpy(locdev_direct,lw.direct.data(),ln_direct*sizeof(int),cudaMemcpyHostToDevice));
 int ln_edge=int(lw.edge.size());auto locdev_edge=alloc<int>(std::max(1,ln_edge));if(ln_edge)CK(cudaMemcpy(locdev_edge,lw.edge.data(),ln_edge*sizeof(int),cudaMemcpyHostToDevice));
 int ln_freeDirect=int(lw.freeDirect.size());auto locdev_freeDirect=alloc<int>(std::max(1,ln_freeDirect));if(ln_freeDirect)CK(cudaMemcpy(locdev_freeDirect,lw.freeDirect.data(),ln_freeDirect*sizeof(int),cudaMemcpyHostToDevice));
 int ln_freeEdge=int(lw.freeEdge.size());auto locdev_freeEdge=alloc<int>(std::max(1,ln_freeEdge));if(ln_freeEdge)CK(cudaMemcpy(locdev_freeEdge,lw.freeEdge.data(),ln_freeEdge*sizeof(int),cudaMemcpyHostToDevice));
 int steps=ceil(duration/dt),stride=std::max(1,int(round(.001/dt)));float tau=.5+3*nu/(C*h);auto start=std::chrono::steady_clock::now();FILE* hist=fopen("history.csv","wx");if(!hist)return 2;fprintf(hist,"step,time,wall,drift,maxrho,mach,qA12,qRemote,qFin1,qMiddle,qFin2,qRear,qLeft,qBoard,qGPU,qCore\n");
 for(int s=1;s<=steps;s++){
 bool sample=s%stride==0||s==steps||s==1;float ramp=speed*(.5-.5*cos(3.141592653589793*std::min(1.,s*dt/.08)));
 if(s==1){collide27<float,float><<<(N+127)/128,128>>>(nullptr,g,N,tau,tags,ramp);CK(cudaGetLastError());}
 float nextRamp=speed*(.5-.5*cos(3.141592653589793*std::min(1.,(s+1)*dt/.08)));
 if(s&1){
 if(sample){
 if(n_direct){fused<float,float,true,true,false,false><<<(n_direct+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_direct,n_direct);CK(cudaGetLastError());}
 if(n_edge){fused<float,float,true,false,false,false><<<(n_edge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_edge,n_edge);CK(cudaGetLastError());}
 if(n_freeDirect){fused<float,float,true,true,true,false><<<(n_freeDirect+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_freeDirect,n_freeDirect);CK(cudaGetLastError());}
 if(n_freeEdge){fused<float,float,true,false,true,false><<<(n_freeEdge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_freeEdge,n_freeEdge);CK(cudaGetLastError());}
 }else{
 if(n_direct){fused<float,float,false,true,false,false><<<(n_direct+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_direct,n_direct);CK(cudaGetLastError());}
 if(n_edge){fused<float,float,false,false,false,false><<<(n_edge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_edge,n_edge);CK(cudaGetLastError());}
 if(n_freeDirect){fused<float,float,false,true,true,false><<<(n_freeDirect+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_freeDirect,n_freeDirect);CK(cudaGetLastError());}
 if(n_freeEdge){fused<float,float,false,false,true,false><<<(n_freeEdge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,dev_freeEdge,n_freeEdge);CK(cudaGetLastError());}
 }
 }else{
 if(sample){
 if(ln_direct){fused<float,float,true,true,false,true><<<(ln_direct+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_direct,ln_direct);CK(cudaGetLastError());}
 if(ln_edge){fused<float,float,true,false,false,true><<<(ln_edge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_edge,ln_edge);CK(cudaGetLastError());}
 if(ln_freeDirect){fused<float,float,true,true,true,true><<<(ln_freeDirect+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_freeDirect,ln_freeDirect);CK(cudaGetLastError());}
 if(ln_freeEdge){fused<float,float,true,false,true,true><<<(ln_freeEdge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_freeEdge,ln_freeEdge);CK(cudaGetLastError());}
 }else{
 if(ln_direct){fused<float,float,false,true,false,true><<<(ln_direct+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_direct,ln_direct);CK(cudaGetLastError());}
 if(ln_edge){fused<float,float,false,false,false,true><<<(ln_edge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_edge,ln_edge);CK(cudaGetLastError());}
 if(ln_freeDirect){fused<float,float,false,true,true,true><<<(ln_freeDirect+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_freeDirect,ln_freeDirect);CK(cudaGetLastError());}
 if(ln_freeEdge){fused<float,float,false,false,true,true><<<(ln_freeEdge+3)/4,64>>>(N,X,Z,Y,tags,g,fld,tau,nextRamp,map,locdev_freeEdge,ln_freeEdge);CK(cudaGetLastError());}
 }
 }
 if(!sample)continue;
 summarize<<<blocks,256>>>(fld,tags,N,parts);CK(cudaGetLastError());CK(cudaMemcpy(diag.data(),parts,sizeof(Stats)*blocks,cudaMemcpyDeviceToHost));
 double sum=0,dr=0,m=0,Q[19]={};for(const auto &st:diag){if(st.bad)return 4;sum+=st.sum;dr=std::max(dr,st.peak);m=std::max(m,sqrt(3.*st.vel2));for(int j=0;j<19;j++)Q[j]+=st.q[j];}
 if(s==steps)CK(cudaMemcpy(host.data(),fld,sizeof(float4)*N,cudaMemcpyDeviceToHost));
 double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();fprintf(hist,"%d,%.12g,%.9g,%.12g,%.12g,%.12g",s,s*dt,wall,sum/(N-count[0]),dr,m);for(int j:{2,4,6,7,8,10,12,13,15,16})fprintf(hist,",%.10g",Q[j]*C*h*h*1000/planes[j]);fprintf(hist,"\n");fflush(hist);if(dr>.04||m>.22||fabs(sum/(N-count[0]))>1e-6||wall>(N==28672000?1800:1000))return 4;
 }
 fclose(hist);FILE* out=fopen("last.bin","wbx");if(!out||fwrite(host.data(),sizeof(float4),N,out)!=size_t(N))return 5;return fclose(out);
}

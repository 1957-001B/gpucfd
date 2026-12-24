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

#include <array>
#ifndef TILE
#define TILE 32768
#endif
constexpr unsigned WIDTH=TILE;
__device__ __forceinline__ unsigned cell(unsigned id,unsigned dir){return (id & ~(WIDTH-1u))*27u+(id & (WIDTH-1u))+dir*WIDTH;}
__device__ __forceinline__ unsigned gatherTile(int id,int i,int j,int X,int Z,int Y,int M,const int* rank){unsigned a=gatherIndex(id,i,j,X,Z,Y,M,rank);return cell(a%unsigned(M),a/unsigned(M));}
#include "pilot.cuh"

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
__global__ void buildGather(int active,int M,int X,int Z,int Y,const int* ids,const int* rank,unsigned* table){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=active)return;
 for(int j=0;j<27;++j)table[i+j*1ULL*M]=gatherTile(ids[i],i,j,X,Z,Y,M,rank);
}

#ifdef __CUDACC__
#define MOM __device__ __forceinline__
#else
#define MOM inline
#endif
// A float with a raw exponent in [L,L+23], L>0, is an integer multiple
// of 2^(L-150) with fewer than 2^47 units. Any signed subset of 54 such
// inputs has magnitude below 2^53 units, so binary64 summation is exact.
MOM bool exactWindow(float lo,float hi){unsigned l=__float_as_uint(lo)>>23,h=__float_as_uint(hi)>>23;return l>0 && h<255 && h-l<=23;}
MOM void projectResidual(const double* d,bool exact,double &e0,double &ex,double &ey,double &ez){
 e0=ex=ey=ez=0;
 if(exact){
  double plane[3]={};
  #pragma unroll
  for(int r=0;r<9;r++){
   int j=3*r;double row=(d[j]+d[j+1])+d[j+2];
   plane[r/3]+=row;
   if(r%3==0)ey-=row;else if(r%3==2)ey+=row;
   ez+=d[j+2]-d[j];
  }
  e0=(plane[0]+plane[1])+plane[2];ex=plane[2]-plane[0];
 }else{
  #pragma unroll
  for(int j=0;j<27;j++){
   double diff=d[j];int b=j/3%3-1,c=j%3-1;
   e0+=diff;if(j==8)ex=-e0;else if(j>=18)ex+=diff;if(j==2)ey=-e0;else if(j>=3&&b!=0)ey+=(b>0?diff:-diff);if(c!=0)ez+=(c>0?diff:-diff);
  }
 }
}
#undef MOM


// Call only with all 54 values finite, normal, and exponent spread <=23.
// At min biased exponent L, one integer unit represents 2^(L-150).
// Maximum partial magnitude <54*2^47 <2^53; every conversion back is exact.
#ifdef __CUDACC__
#define FIXED __device__ __forceinline__
#else
#define FIXED inline
#endif
FIXED long long encodeFloat(float x,unsigned baseExp){
 unsigned u=__float_as_uint(x);
 int mant=int((u&0x7fffffu)|0x800000u);
 int sign=-int(u>>31);
 int signedMant=(mant^sign)-sign;
 unsigned shift=((u>>23)&255u)-baseExp;
 return static_cast<long long>(signedMant)*int(1u<<shift);
}
FIXED void fixedMoments(const float* before,const float* after,float lo,double &e0,double &ex,double &ey,double &ez){
 unsigned baseExp=__float_as_uint(lo)>>23;
 long long plane[3]={},sy=0,sz=0;
 #pragma unroll
 for(int r=0;r<9;++r){
  long long d[3];
  #pragma unroll
  for(int t=0;t<3;t++)d[t]=encodeFloat(before[3*r+t],baseExp)-encodeFloat(after[3*r+t],baseExp);
  long long row=(d[0]+d[1])+d[2];plane[r/3]+=row;
  if(r%3==0)sy-=row;else if(r%3==2)sy+=row;
  sz+=d[2]-d[0];
 }
 double unit=__hiloint2double((baseExp+873u)<<20,0u);
 e0=double((plane[0]+plane[1])+plane[2])*unit;
 ex=double(plane[2]-plane[0])*unit;ey=double(sy)*unit;ez=double(sz)*unit;
}
#undef FIXED

__global__ void describeWarp(int active,int pitch,const unsigned* table,unsigned* desc){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=pitch)return;
 int lane=i&31; bool ok=i<active;
 for(int j=0;j<27;j++){
   unsigned idx=i<active?table[i+j*1ULL*pitch]:0;
   unsigned base=__shfl_sync(0xffffffffu,idx,0);
   ok &= idx==base+lane;
   if(lane==j)desc[i]=base;
 }
 bool full=__all_sync(0xffffffffu,ok);
 if(lane>=27)desc[i]=unsigned(full);
}
template<class S,class T,bool save,bool passive,bool local> __global__ void  fused(int M,const unsigned char* tags,S* src,float4* field,T tau,float ramp,const unsigned* table,const unsigned* desc,const int* ids,int offset,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x+(offset&~31);if(i<offset||i>=offset+count)return;
 S localIn[27],corner[8];unsigned loc[27];
 if(!local && (i&~31)>=offset && (i|31)<offset+count && desc[i|31]){
   unsigned entry=desc[i];
   #pragma unroll
   for(int j=0;j<27;j++){loc[j]=__shfl_sync(0xffffffffu,entry,j)+(i&31);localIn[j]=src[loc[j]];}
 }else{
   #pragma unroll
   for(int j=0;j<27;j++){loc[j]=local?(cell(i,26u-j)):(j==13?cell(i,13):table[i+j*1ULL*M]);localIn[j]=src[loc[j]];}
 }
 T dr=0,u=0,v=0,w=0;

 #pragma unroll
 for(int j=0;j<27;j++){T f=localIn[j];dr+=f;if(j==8)u=-dr;else if(j>=18)u+=f;if(j==2)v=-dr;else if(j>=3&&(j/3%3-1)!=0)v+=((j/3%3-1)>0?f:-f);if((j%3-1)!=0) w+=((j%3-1)>0?f:-f);}
 if(save)field[ids[i]]=make_float4(u/(1+dr),v/(1+dr),w/(1+dr),dr);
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
 float post[27];float minval=__uint_as_float(0x7f800000u),maxval=0;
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
  post[j]=rounded;if(!passive)den+=double(f);
  minval=fminf(minval,fminf(fabsf(f),fabsf(rounded)));maxval=fmaxf(maxval,fmaxf(fabsf(f),fabsf(rounded)));
  if(a&&b&&c)corner[(a+1)*2+(b+1)+(c+1)/2]=rounded;
  else src[loc[26-j]]=rounded;
 }
 if(exactWindow(minval,maxval)){
  fixedMoments(localIn,post,minval,e0,ex,ey,ez);
 }else{
  double residual[27];
  #pragma unroll
  for(int j=0;j<27;j++)residual[j]=double(localIn[j])-double(post[j]);
  projectResidual(residual,false,e0,ex,ey,ez);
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
 CK(cudaMemcpyToSymbol(K,k,sizeof k));CK(cudaMemcpyToSymbol(U0,u0,sizeof u0));auto tags=alloc<unsigned char>(N);CK(cudaMemcpy(tags,t.data(),N,cudaMemcpyHostToDevice));auto fld=alloc<float4>(N);vector<float4> host(N);constexpr int blocks=2048;auto parts=alloc<Stats>(blocks);vector<Stats> diag(blocks);
 Dense dense(t,k);int M=int(dense.ids.size());int cut=dense.cut;
 int pitch=(M+WIDTH-1u)&~(WIDTH-1u); if(!M||27ULL*pitch>0xffffffffULL||M!=N-count[0])return 2;
 auto ids=alloc<int>(M);auto rank=alloc<int>(N);auto codes=alloc<unsigned char>(pitch);auto table=alloc<unsigned>(27ULL*pitch);auto desc=alloc<unsigned>(pitch);float* g=alloc<float>(27ULL*pitch);
 CK(cudaMemcpy(ids,dense.ids.data(),M*sizeof(int),cudaMemcpyHostToDevice));CK(cudaMemcpy(rank,dense.rank.data(),N*sizeof(int),cudaMemcpyHostToDevice));CK(cudaMemset(codes,0,pitch));CK(cudaMemcpy(codes,dense.codes.data(),M,cudaMemcpyHostToDevice));
 buildGather<<<(M+127)/128,128>>>(M,pitch,X,Z,Y,ids,rank,table);CK(cudaGetLastError());CK(cudaDeviceSynchronize());CK(cudaFree(rank));describeWarp<<<(pitch+127)/128,128>>>(M,pitch,table,desc);CK(cudaGetLastError());CK(cudaDeviceSynchronize());
 int steps=ceil(duration/dt),stride=std::max(1,int(round(.001/dt)));float tau=.5+3*nu/(C*h);// AA dependency: each population location has one owner per step; the
// owner on the next pass is either the same cell or an adjacent cell.
// Advance swept fronts with one layer of offset per pass. The periodic
// seam wraps a negative start; the last slab drains the remaining fronts.
 auto param=[](const char*key,int def){return getenv(key)?atoi(getenv(key)):def;};
 int deep=param("DEPTH",3),slab=param("SLAB",8),block=param("BLOCK",128),usegraph=param("GRAPH",1);
 if(deep<1||deep>16||deep>Y/2||slab<1||slab>Y||block<32||block>256||block%32)return 9;
 cudaStream_t st;CK(cudaStreamCreate(&st));cudaGraphExec_t graphs[2]={};
 std::vector<int> bands={0};std::vector<std::array<int,2>> yoff(Y+1);
 for(int pass=0;pass<2;pass++){
   int i=pass?cut:0,last=pass?M:cut;
   for(int y=0;y<=Y;y++){
     while(i<last && dense.ids[i]<X*Z*y)++i;
     yoff[y][pass]=i;
   }
 }
 int prev=0;for(int y=1;y<=Y;y++){
   if(y==Y || (y>=deep && Y-y>=deep && ((param("ADAPT",0)==0 && y-prev>=slab)||(param("ADAPT",0)!=0 && yoff[y][0]+yoff[y][1]-yoff[prev][0]-yoff[prev][1]>=M*slab/Y)))){bands.push_back(y);prev=y;}
 }
 auto launch=[&](int s0,int depth,bool output){
  float ramps[16];for(int t0=0;t0<depth;t0++)ramps[t0]=speed*(.5-.5*cos(3.141592653589793*std::min(1.,(s0+t0+1)*dt/.08)));
  for(unsigned j0=1;j0<bands.size();++j0)for(int t0=0;t0<depth;++t0){
    int a0=bands[j0-1]-t0,b0=bands[j0]-t0;
    if(j0==1)a0=t0-depth+1;
    if(j0+1==bands.size())b0=Y+t0-depth+1;
    auto section=[&](int ya,int yb){
      int la=yoff[ya][0],lb=yoff[yb][0],ra=yoff[ya][1],rb=yoff[yb][1];
      #define DISP(SAVE,LOCAL) do{if(lb>la)fused<float,float,SAVE,true,LOCAL><<<(lb-la+(la&31)+block-1)/block,block,0,st>>>(pitch,codes,g,fld,tau,ramps[t0],table,desc,ids,la,lb-la); if(rb>ra)fused<float,float,SAVE,false,LOCAL><<<(rb-ra+(ra&31)+block-1)/block,block,0,st>>>(pitch,codes,g,fld,tau,ramps[t0],table,desc,ids,ra,rb-ra);}while(0)
      if((s0+t0)&1){if(output){DISP(true,false);}else{DISP(false,false);}}else{if(output){DISP(true,true);}else{DISP(false,true);}}
      #undef DISP
    };
    if(a0<0){section(Y+a0,Y);a0=0;}section(a0,b0);
  }
  CK(cudaGetLastError());
 };

 auto start=std::chrono::steady_clock::now();FILE* hist=fopen("history.csv","wx");if(!hist)return 2;fprintf(hist,"step,time,wall,drift,maxrho,mach,qA12,qRemote,qFin1,qMiddle,qFin2,qRear,qLeft,qBoard,qGPU,qCore\n");
 for(int s=1;s<=steps;s++){
 bool sample=s%stride==0||s==steps||s==1;float ramp=speed*(.5-.5*cos(3.141592653589793*std::min(1.,s*dt/.08)));
 if(s==1){collide27<float,float><<<(M+127)/128,128>>>(nullptr,g,pitch,tau,codes,ramp);CK(cudaGetLastError());}
 int endstep=std::min(steps,((s/stride)+1)*stride);
 int dep=sample?1:std::min(deep,endstep-s);
 if(dep==deep && !sample && usegraph && s*dt>=.08){
   auto &e=graphs[s&1];if(!e){cudaGraph_t graph;CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));launch(s,dep,false);CK(cudaStreamEndCapture(st,&graph));CK(cudaGraphInstantiate(&e,graph,0));CK(cudaGraphDestroy(graph));}
   CK(cudaGraphLaunch(e,st));
 }else launch(s,dep,sample);
 s+=dep-1;
 if(sample)CK(cudaStreamSynchronize(st));

 if(!sample)continue;
 summarize<<<blocks,256>>>(fld,tags,N,parts);CK(cudaGetLastError());CK(cudaMemcpy(diag.data(),parts,sizeof(Stats)*blocks,cudaMemcpyDeviceToHost));
 double sum=0,dr=0,m=0,Q[19]={};for(const auto &statRow:diag){if(statRow.bad)return 4;sum+=statRow.sum;dr=std::max(dr,statRow.peak);m=std::max(m,sqrt(3.*statRow.vel2));for(int j=0;j<19;j++)Q[j]+=statRow.q[j];}
 if(s==steps)CK(cudaMemcpy(host.data(),fld,sizeof(float4)*N,cudaMemcpyDeviceToHost));
 double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();fprintf(hist,"%d,%.12g,%.9g,%.12g,%.12g,%.12g",s,s*dt,wall,sum/(N-count[0]),dr,m);for(int j:{2,4,6,7,8,10,12,13,15,16})fprintf(hist,",%.10g",Q[j]*C*h*h*1000/planes[j]);fprintf(hist,"\n");fflush(hist);if(dr>.04||m>.22||fabs(sum/(N-count[0]))>1e-6||wall>(N==28672000?1800:1000))return 4;
 }
 fclose(hist);FILE* out=fopen("last.bin","wbx");if(!out||fwrite(host.data(),sizeof(float4),N,out)!=size_t(N))return 5;return fclose(out);
}

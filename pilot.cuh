// Experimental post-stream D3Q27 slot. Periodic x,y; stationary halfway z walls.
// Separate buffers: collide, optionally filter every third update, then stream.
template<class T> __host__ __device__ inline T factor27(int a,T u){return a?(T(1)/3+u*u+a*u)/2:T(2)/3-u*u;}
template<class S,class T> __global__ void collide27(const S* in,S* out,int N,T tau,const unsigned char* tags,float ramp){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N||!tags[i])return;
 T dr=0,u=0,v=0,w=0;
 for(int j=0;j<27;j++){T f=in[i+j*1ULL*N];dr+=f;u+=(j/9-1)*f;v+=(j/3%3-1)*f;w+=(j%3-1)*f;}
 T rho=1+dr;u/=rho;v/=rho;w/=rho;
 bool lateral=(tags[i]==15||tags[i]==16);T force=drive(tags[i],lateral?v:u,ramp);
 T xx=-dr/3-rho*u*u, yy=-dr/3-rho*v*v, zz=-dr/3-rho*w*w,xy=-rho*u*v,xz=-rho*u*w,shearYZ=-rho*v*w;
 for(int j=0;j<27;j++){int a=j/9-1,b=j/3%3-1,c=j%3-1;T f=in[i+j*1ULL*N];xx+=a*a*f;yy+=b*b*f;zz+=c*c*f;xy+=a*b*f;xz+=a*c*f;shearYZ+=b*c*f;}
 const T subgrid=T(0.16);
 T norm=sqrtf(2*(xx*xx+yy*yy+zz*zz+2*(xy*xy+xz*xz+shearYZ*shearYZ)));
 tau=T(.5)*(tau+sqrtf(tau*tau+18*subgrid*subgrid*norm/rho));
 for(int j=0;j<27;j++){
  int a=j/9-1,b=j/3%3-1,c=j%3-1;
  T wx=factor27(a,T(0)),wy=factor27(b,T(0)),wz=factor27(c,T(0));
  T dx=a?(u*u+a*u)/2:-u*u,dy=b?(v*v+b*v)/2:-v*v,dz=c?(w*w+c*w)/2:-w*w;
  T yz=(wy+dy)*(wz+dz);T eq=dr*wx*wy*wz+rho*(dx*yz+wx*(dy*(wz+dz)+wy*dz));
  T delta=rho*yz*force*(a?(2*u+force+a)/2:-(2*u+force));
  if(lateral)delta=rho*(wx+dx)*(wz+dz)*force*(b?(2*v+force+b)/2:-(2*v+force));
  T f=in[i+j*1ULL*N];T X=wx+dx,Y=wy+dy,Z=wz+dz;
  T A=3*a*a-2,B=3*b*b-2,C=3*c*c-2;
  T X1=T(.5)*a+A*u,Y1=T(.5)*b+B*v,Z1=T(.5)*c+C*w;
  T rec=T(.5)*(xx*A*Y*Z+yy*B*X*Z+zz*C*X*Y)+xy*X1*Y1*Z+xz*X1*Z1*Y+shearYZ*Y1*Z1*X;
  out[i+j*1ULL*N]=S(eq+delta+(1-1/tau)*T(.5)*(f-eq+rec));
 }
#ifdef CORRECT
 // FP32 collision. Accumulate the residual AFTER storage rounding in double.
 // Correct eight corners by the minimum squared increment on that support.
 double e0=0,ex=0,ey=0,ez=0,den=1;
 for(int j=0;j<27;j++){
  double prior=in[i+j*1ULL*N],diff=prior-double(out[i+j*1ULL*N]);den+=prior;
  e0+=diff;ex+=(j/9-1)*diff;ey+=(j/3%3-1)*diff;ez+=(j%3-1)*diff;
 }
 if(lateral)ey+=den*double(force);else ex+=den*double(force);
 for(int a=-1;a<=1;a+=2)for(int b=-1;b<=1;b+=2)for(int c=-1;c<=1;c+=2){
  int j=(a+1)*9+(b+1)*3+c+1;
  out[i+j*1ULL*N]=S(double(out[i+j*1ULL*N])+.125*(e0+a*ex+b*ey+c*ez));
 }

#endif
}

#pragma once
#include <vector>
#include <cassert>
struct Dense {
 std::vector<int> ids,rank;
 std::vector<unsigned char> codes;
 int cut=0;
 Dense(const std::vector<unsigned char>& mask,const float* weights):rank(mask.size(),-1){
  for(int pass=0;pass<2;++pass){
   for(int id=0;id<int(mask.size());++id)if(mask[id]&&int(weights[mask[id]]!=0.f)==pass){rank[id]=int(ids.size());ids.push_back(id);codes.push_back(mask[id]);}
   if(!pass)cut=int(ids.size());
  }
 }
};
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned gatherIndex(int id,int i,int j,int X,int Z,int Y,int M,const int* rank){
 int x=id%X-(j/3%3-1),z=id/X%Z-(j%3-1),y=id/(X*Z)-(j/9-1);
 if(y<0)y+=Y;else if(y==Y)y=0;
 int row=(x>=0&&x<X&&z>=0&&z<Z)?rank[x+X*(z+Z*y)]:-1;
 return row<0 ? unsigned(i)+(26u-j)*unsigned(M) : unsigned(row)+unsigned(j)*unsigned(M);
}

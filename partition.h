#pragma once
#include <vector>
#include <algorithm>
// Preserve the memory order within each list. A warp is direct only if every active lane is interior.
struct Work {std::vector<int> direct, edge, freeDirect, freeEdge;};
inline Work partition(const unsigned char* tags,const unsigned* links,int N,int plane,const float* weights){
 Work w;
 for(int start=0;start<N;start+=32){bool live=false,regular=true,freeFlow=true;
  for(int i=start;i<std::min(start+32,N);i++)if(tags[i]){live=true;freeFlow&=weights[tags[i]]==0.f;regular&=i>=plane&&i<N-plane&&links[i]==0x7ffffffu;}
  if(live)(freeFlow?(regular?w.freeDirect:w.freeEdge):(regular?w.direct:w.edge)).push_back(start);
 }return w;
}
inline Work localgroups(const unsigned char* tags,const unsigned* links,int N,int plane,const float* weights){
 Work w;
 for(int start=0;start<N;start+=16){bool live=false,regular=true,freeFlow=true;
  for(int i=start;i<std::min(start+16,N);i++)if(tags[i]){live=true;freeFlow&=weights[tags[i]]==0.f;regular&=i>=plane&&i<N-plane&&links[i]==0x7ffffffu;}
  if(live)(freeFlow?(regular?w.freeDirect:w.freeEdge):(regular?w.direct:w.edge)).push_back(start);
 }return w;
}

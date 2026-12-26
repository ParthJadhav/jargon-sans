#include "harfbuzz.cc"
#include <iostream>
#include <string>
#include <algorithm>
#include <vector>
// usage: meter font.ttf [top N lookups] [off] < lines ; prints used, budget, ok, glyphs, text
int main(int c,char**v){ hb_blob_t*b=hb_blob_create_from_file(v[1]); hb_font_t*f=hb_font_create(hb_face_create(b,0));
 int top=c>2?atoi(v[2]):0; bool strict=c>3&&!strcmp(v[3],"strict"); hb_meter_free=!strict; std::string l; double worst=0; long n=0,over=0;
 while(std::getline(std::cin,l)){ hb_buffer_t*u=hb_buffer_create(); hb_buffer_add_utf8(u,l.c_str(),l.size(),0,l.size()); hb_buffer_guess_segment_properties(u); hb_shape(f,u,0,0);
  double r=(double)hb_meter_used/hb_meter_budget; n++; over+=r>1; worst=std::max(worst,r); if(!top){ long w=0; unsigned g; auto*p=hb_buffer_get_glyph_positions(u,&g); for(unsigned i=0;i<g;i++)w+=p[i].x_advance; printf("%.3f\t%d\t%d\t%d\t%u\t%ld\t%s\n",r,hb_meter_used,hb_meter_budget,(int)hb_buffer_allocation_successful(u),g,w,l.c_str());} hb_buffer_destroy(u);}
 if(top){ std::vector<std::pair<long,int>> x; long tot=0; for(int i=0;i<20000;i++){ x.push_back({hb_meter[0][i],i}); tot+=hb_meter[0][i]; } std::sort(x.rbegin(),x.rend()); printf("lines %ld over %ld worst %.2f total gsub %ld\n",n,over,worst,tot); for(int i=0;i<top;i++)printf("%d\t%ld\t%.1f%%\n",x[i].second,x[i].first,100.*x[i].first/tot);}
}

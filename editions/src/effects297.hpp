// Included inside namespace azul. Eight color features, all 70 complete
// factory compositions, then the three scarcity cutoffs for ten color pairs.
namespace effect297 {
using Shops = std::array<Counts,6>;
inline int count(const Counts& b) {
    int n=0;
    for(auto x:b)n+=x;
    return n;
}
struct Constants {
    double bin[101][21]{};
    double tail[101][41][3]{};
    double color[101][21][8]{};
    int lookup[3125]{};
    int factory[70][5]{};
    Constants() {
        for(int n=0;n<=100;++n){
            bin[n][0]=1.;
            for(int k=1;k<=std::min(20,n);++k)bin[n][k]=bin[n][k-1]*(n-k+1)/k;
        }
        for(int n=20;n<=100;++n){
            for(int c=0;c<=std::min(n,40);++c){
                for(int k=0;k<=10;++k)for(int b=0;b<3;++b)if(k<=4+3*b)
                    tail[n][c][b]+=bin[c][k]*bin[n-c][20-k]/bin[n][20];
                if(c<=20)for(int k=0;k<4;++k) {
                    color[n][c][k]=5.*bin[c][k+1]*bin[n-c][3-k]/bin[n][4];
                    color[n][c][k+4]=bin[c][k]*bin[n-c][20-k]/bin[n][20];
                }
            }
        }
        std::fill_n(lookup,3125,-1);
        int k=0;
        for(int a=0;a<=4;++a)for(int b=0;b<=4-a;++b)
        for(int c=0;c<=4-a-b;++c)for(int d=0;d<=4-a-b-c;++d){
            int e=4-a-b-c-d;
            int values[]={a,b,c,d,e};
            std::copy_n(values,5,factory[k]);
            lookup[a+5*b+25*c+125*d+625*e]=k++;
        }
        if(k!=70)throw std::logic_error("wrong number of factory profiles");
    }
};
inline const Constants& table(){static const Constants t;return t;}
struct Coefficients {
    std::array<float,140> w{};
    double expected=0.;
    Coefficients(const Counts& pool,const float* v) {
        const auto& t=table();
        int n=count(pool);
        if(n<20 || n>100)throw std::logic_error("bad reservoir size");
        for(int i=0;i<140;++i) {
            if(!std::isfinite(v[i]) || std::abs(v[i])>.10001)throw std::logic_error("coefficient range");
            w[i]=v[i];
        }
        for(int c=0;c<5;++c) {
            if(pool[c]>20)throw std::logic_error("bad color count");
            for(int k=0;k<8;++k)expected+=t.color[n][pool[c]][k]*w[8*c+k];
        }
        for(int i=0;i<70;++i) {
            double ways=1.;
            for(int c=0;c<5;++c)ways*=t.bin[pool[c]][t.factory[i][c]];
            expected+=5.*w[40+i]*ways/t.bin[n][4];
        }
        int pos=110;
        for(int a=0;a<5;++a)for(int b=a+1;b<5;++b)for(int k=0;k<3;++k)
            expected+=w[pos++]*t.tail[n][pool[a]+pool[b]][k];
    }
    double effect(const Shops& fresh) const {
        int totals[5]{};
        double value=0.;
        for(int j=0;j<5;++j){
            int id=0;
            for(int c=4;c>=0;--c) {
                const int n=fresh[j][c];
                if(n>4)throw std::logic_error("invalid shop");
                id=5*id+n;
                if(n)value+=w[c*8+n-1];
                totals[c]+=n;
            }
            int q=table().lookup[id];
            if(q<0)throw std::logic_error("partial shop");
            value+=w[40+q];
        }
        int pos=110;
        for(int c=0;c<5;++c){
            if(totals[c]<4)value+=w[8*c+4+totals[c]];
            for(int d=c+1;d<5;++d)for(int k=0;k<3;++k) {
                if(totals[c]+totals[d]<=4+3*k)value+=w[pos];
                ++pos;
            }
        }
        return value-expected;
    }
};
}

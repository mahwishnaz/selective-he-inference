// Two processes on separate hosts. Binary stdio frames over SSH, Linux x86-64.
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <fstream>
#include <iostream>
#include <chrono>
#include <map>
using namespace lbcrypto;
using namespace std;
using CT=Ciphertext<DCRTPoly>;
using Vec=vector<double>;
using Mat=vector<Vec>;
using Clk=chrono::steady_clock;
double sec(Clk::time_point t){return chrono::duration<double>(Clk::now()-t).count();}
constexpr int H=64,B=16,S=16384;
struct Case {string name;int d,n,deg; Mat x,w,coef,truth;Vec bias;};
Mat mat(istream& f,int m,int n) {Mat a(m,Vec(n));for(auto& r:a) for(auto& v:r) if(!(f>>v)) throw runtime_error("bad input");return a;}

void emit(const string& body){
    uint64_t n=body.size();
    cout.write((char*)&n,sizeof(n)); cout.write(body.data(),n); cout.flush();
    if(!cout)throw runtime_error("write");
}
string take(){
    uint64_t n;
    if(!cin.read((char*)&n,sizeof(n)) || n>(1ULL<<30))throw runtime_error("frame");
    string buf(n,0);
    if(!cin.read(buf.data(),n))throw runtime_error("short");
    return buf;
}
size_t transmit(CT c){
    ostringstream ss(ios::binary); Serial::Serialize(c,ss,SerType::BINARY);auto buf=ss.str();
    emit(buf);return buf.size();
}
CT receive(size_t& n){
    auto buf=take();n=buf.size();istringstream ss(buf,ios::binary);CT c;
    Serial::Deserialize(c,ss,SerType::BINARY);return c;
}

struct Gate {
    bool compact;
    vector<uint8_t> ids;
    vector<int32_t> weights;
    vector<int64_t> offsets;
    int bits=0;
    Gate(string path,bool is_compact):compact(is_compact),ids(478){
        ifstream in(path,ios::binary);
        if(compact){
            uint16_t h[8]; in.read((char*)h,16);
            if(!in || memcmp(h,"RDB1",4) || h[2]!=80 || h[3]!=398 || h[4]>30 || h[4]<16 || h[5]!=64 || h[6] || h[7]!=1)throw runtime_error("decoder header");
            bits=h[4];weights.resize(398*80); offsets.resize(398);
        }
        in.read((char*)ids.data(),478);
        if(compact){
            in.read((char*)weights.data(),weights.size()*4);
            in.read((char*)offsets.data(),offsets.size()*8);
        }
        if(!in || in.peek()!=EOF)throw runtime_error("decoder length");
        for(auto id:ids)if(id>=49 || id%7==id/7)throw runtime_error("pair");
    }
    int decide(const Vec &v){
        bool ok[49]={};
        int64_t x[478];
        for(int j=0;j<(int)v.size();j++){
            if(!isfinite(v[j]) || abs(v[j])>=68719476736.)return -1;
            x[j]=llrint(v[j]*16777216.);
            if(x[j]>257)ok[ids[j]]=true;
        }
        if(compact)for(int j=0;j<398;j++){
            __int128 s=0;
            for(int k=0;k<80;k++)s+=(__int128)x[k]*weights[80*j+k];
            if(s*65536>(__int128)offsets[j]*(1LL<<bits))ok[ids[j+80]]=true;
        }
        int answer=-1;
        for(int i=0;i<7;i++){
            bool win=true;
            for(int j=0;j<7;j++)if(j!=i && !ok[i*7+j])win=false;
            if(win){if(answer!=-1)return -1;answer=i;}
        }
        return answer;
    }
};

int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    if(argc<6)return 1;
    bool client=string(argv[3])=="client";
    int towers=stoi(argv[4]);
    auto startup=Clk::now();
    int depth=stoi(argv[1]),scale=stoi(argv[2]);
    CCParams<CryptoContextCKKSRNS> pr;
    pr.SetMultiplicativeDepth(depth);pr.SetScalingModSize(scale);pr.SetFirstModSize(60);
    pr.SetBatchSize(S); pr.SetRingDim(2*S); pr.SetSecurityLevel(HEStd_128_classic);
    pr.SetScalingTechnique(FLEXIBLEAUTO);
    auto cc=GenCryptoContext(pr);
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);

    KeyPair<DCRTPoly> kp;
    if(client){
        kp=cc->KeyGen(); cc->EvalMultKeyGen(kp.secretKey);
    vector<int32_t> rotations;
    for(int k:{1,2,3,4,5,6,7,8,16,24,32,40,48,56}) rotations.push_back(B*k);
    for(int k=H*B;k<S;k*=2) rotations.push_back(k);
    cc->EvalRotateKeyGen(kp.secretKey,rotations);

        ostringstream ek(ios::binary),rot(ios::binary);
        cc->SerializeEvalMultKey(ek,SerType::BINARY);
        cc->SerializeEvalAutomorphismKey(rot,SerType::BINARY);
        double local=sec(startup);
        emit(ek.str());emit(rot.str());
        if(take()!="ready")return 2;
        cerr<<"setup,"<<depth<<","<<scale<<","<<towers<<","<<local<<","<<sec(startup)<<","<<ek.tellp()<<","<<rot.tellp()<<endl;
    }else{
        istringstream ek(take(),ios::binary),rot(take(),ios::binary);
        cc->DeserializeEvalMultKey(ek,SerType::BINARY);
        cc->DeserializeEvalAutomorphismKey(rot,SerType::BINARY);
        emit("ready");
    }
    for(int ai=5;ai<argc;ai++){
        ifstream f(argv[ai]); Case q; int batches;
        if(!(f>>q.name>>q.d>>q.n>>q.deg>>batches)||(q.n!=80&&q.n!=478)||q.d>16)return 3;
        size_t up=0,down=0;
        bool use_diag = q.name.find("diag")!=string::npos;
        int lanes=S/(B*H),chunks=(q.n+lanes-1)/lanes;
        if(client){
            q.x=mat(f,batches*B,q.d);q.truth=mat(f,batches*B,q.n);
            ofstream decoded(q.name+".decoded");decoded<<setprecision(17);
            ofstream labels(q.name+".labels"); Gate gate(string(argv[ai])+".gate",q.n==80);
            if(take()!=q.name)return 4;
            for(int b=-1;b<batches;b++){
                auto t=Clk::now();
            Vec x(S);
            for(int i=0;i<S;i++)if(i/(B*H)<q.d)x[i]=q.x[max(b,0)*B+i%B][i/(B*H)];
            auto ct=cc->Encrypt(kp.publicKey,cc->MakeCKKSPackedPlaintext(x));

                double enc=sec(t);
                up=transmit(ct);auto recv=receive(down);
                auto tick=Clk::now();
            Plaintext res;if(!cc->Decrypt(kp.secretKey,recv,&res).isValid)return 6;res->SetLength(S);
            auto vals=res->GetRealPackedValue();double dec=sec(tick);double err=0;
            int results[B]; Mat values(B,Vec(q.n));
            for(int r=0;r<B;r++){
                for(int j=0;j<q.n;j++)values[r][j]=vals[(use_diag?j:((j%lanes)*H+j/lanes))*B+r];
                results[r]=gate.decide(values[r]);
            }
            double dt=sec(t);
            for(int r=0;r<B;r++){
                for(int j=0;j<q.n;j++){
                    double v=values[r][j];if(!isfinite(v))return 3;
                    err=max(err,abs(q.truth[max(b,0)*B+r][j]-v));
                    if(b>=0)decoded<<v<<" ";
                }
                if(b>=0){decoded<<"\n";labels<<results[r]<<"\n";}
            }

                cerr<<setprecision(12)<<"sample,"<<q.name<<","<<depth<<","<<scale<<","<<towers<<","<<b<<","<<enc<<","<<dec<<","<<dt<<","<<up<<","<<down<<","<<err<<","<<recv->GetLevel()<<endl;
            }
            continue;
        }
        q.w=mat(f,H,q.d);q.bias=mat(f,1,H)[0];q.coef=mat(f,q.n,1+q.deg*H);
        // Each row stores one [constant, H linear, H quadratic, ...] score polynomial.
        // Slot d*H*B+h*B+r carries x_r[d]. The first sum replicates z_h across d.
        Vec w(S),bias(S),outbias(S);
        for(int i=0;i<S;i++){
            int a=i/(B*H),h=(i/B)%H;w[i]=a<q.d?q.w[h][a]:0;bias[i]=q.bias[h];
            if(i/B<q.n)outbias[i]=q.coef[i/B][0];
        }
        auto ptw=cc->MakeCKKSPackedPlaintext(w);
        map<pair<int,int>,Plaintext> masks;
        Plaintext pb,po; vector<Plaintext> poMask(chunks);
        emit(q.name);
        for(int b=-1;b<batches;b++){

            auto in=receive(up);
            auto z=cc->EvalMult(in,ptw);
            for(int step=H*B;step<S;step*=2) z=cc->EvalAdd(z,cc->EvalRotate(z,step));
            if(b<0)pb=cc->MakeCKKSPackedPlaintext(bias,z->GetNoiseScaleDeg(),z->GetLevel());
            z=cc->EvalAdd(z,pb);
            vector<CT> powers(q.deg+1);powers[1]=z;
            for(int p=2;p<=q.deg;p++)powers[p]=p%2?cc->EvalMult(powers[p/2],powers[p/2+1]):cc->EvalSquare(powers[p/2]);

            CT out;
            if(use_diag){
            int last=q.deg;
            // Baby-step/giant-step diagonal evaluation. Input preactivations repeat
            // every 64 lanes. Accumulate powers before each 8-lane giant step.
            vector<vector<CT>> baby(q.deg+1, vector<CT>(8));
            for(int p=1;p<=last;p++)for(int j=0;j<8;j++)
                baby[p][j]=j?cc->EvalRotate(powers[p],B*j):powers[p];

            for(int g=0;g<H;g+=8){
                CT block;
                for(int p=1;p<=last;p++)for(int j=0;j<8;j++){
                    auto key=make_pair(p,g+j);
                    if(b<0){
                        Vec mask(S);
                        for(int i=0;i<q.n*B;i++)
                            mask[(i+B*g)%S]=
                                q.coef[i/B][1+(p-1)*H+(i/B+g+j)%H];
                        masks[key]=cc->MakeCKKSPackedPlaintext(mask,1,baby[p][j]->GetLevel());
                    }
                    auto term=cc->EvalMult(baby[p][j],masks[key]);
                    block=block?cc->EvalAdd(block,term):term;
                }
                out=g?cc->EvalAdd(out,cc->EvalRotate(block,B*g)):block;
            }

            if(b<0)po=cc->MakeCKKSPackedPlaintext(outbias,out->GetNoiseScaleDeg(),out->GetLevel());
            out=cc->EvalAdd(out,po);
            }else{
            vector<CT> outs(chunks);
            for(int ch=0; ch<chunks; ++ch) {
                int start=ch*lanes, count=min(lanes,q.n-start);
                CT out;
                for(int p=1;p<=q.deg;p++){
                    auto key=make_pair(p,ch);
                    if(b<0){
                        Vec mask(S);
                        for(int i=0;i<count*B*H;i++){
                            int row=start+i/(B*H),h=(i/B+ch)%H;
                            // Chunk ch sums a window beginning at hidden lane ch.
                            mask[(i+ch*B)%S]=q.coef[row][1+(p-1)*H+h];
                        }
                        masks[key]=cc->MakeCKKSPackedPlaintext(mask,1,powers[p]->GetLevel());
                    }
                    auto term=cc->EvalMult(powers[p],masks[key]);
                    out=out?cc->EvalAdd(out,term):term;
                }
                for(int step=B;step<B*H;step*=2)out=cc->EvalAdd(out,cc->EvalRotate(out,step));
                if(b<0){
                    Vec keep(S),offset(S);
                    for(int i=0;i<count;i++)for(int r=0;r<B;r++){
                        keep[i*B*H+ch*B+r]=1;offset[i*B*H+ch*B+r]=q.coef[start+i][0];
                    }
                    masks[{0,ch}]=cc->MakeCKKSPackedPlaintext(keep,1,out->GetLevel());
                    outbias=offset;
                }
                out=cc->EvalMult(out,masks[{0,ch}]);
                if(b<0)poMask[ch]=cc->MakeCKKSPackedPlaintext(outbias,out->GetNoiseScaleDeg(),out->GetLevel());
                outs[ch]=cc->EvalAdd(out,poMask[ch]);
            }
            for(int ch=1;ch<chunks;ch++)outs[0]=cc->EvalAdd(outs[0],outs[ch]);
            outs.resize(1);

                out=outs[0];
            }
            if(towers)out=cc->Compress(out,towers,2);
            transmit(out);
        }
    }
}

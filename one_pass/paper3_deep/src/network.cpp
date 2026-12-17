// Two processes on separate hosts. Binary stdio frames over SSH, Linux x86-64.
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cmath>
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
constexpr int H=16,B=16,S=16384;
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
    for(int k:{1,2,4,8}) rotations.push_back(B*k);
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
        if(!(f>>q.name>>q.d>>q.n>>q.deg>>batches)||q.n>64||q.d>64)return 3;
        size_t up=0,down=0;
        if(client){
            q.x=mat(f,batches*B,q.d);q.truth=mat(f,batches*B,q.n);
            ofstream decoded(q.name+".decoded");decoded<<setprecision(17);
            if(take()!=q.name)return 4;
            for(int b=-1;b<batches;b++){
                auto t=Clk::now();
            Vec x(S);
            for(int i=0;i<S;i++)if(i/(B*H)<q.d)x[i]=q.x[max(b,0)*B+i%B][i/(B*H)];
            auto ct=cc->Encrypt(kp.publicKey,cc->MakeCKKSPackedPlaintext(x));

                double enc=sec(t);
                up=transmit(ct);auto recv=receive(down);
                auto tick=Clk::now();
            Plaintext res;cc->Decrypt(kp.secretKey,recv,&res);res->SetLength(q.n*B*H);
            auto vals=res->GetRealPackedValue();double dec=sec(tick);double dt=sec(t),err=0;
            for(int r=0;r<B;r++){
                for(int j=0;j<q.n;j++){
                    double v=vals[j*H*B+r];if(!isfinite(v))return 3;
                    err=max(err,abs(q.truth[max(b,0)*B+r][j]-v));
                    if(b>=0)decoded<<v<<" ";
                }
                if(b>=0)decoded<<"\n";
            }

                cerr<<setprecision(12)<<"sample,"<<q.name<<","<<depth<<","<<scale<<","<<towers<<","<<b<<","<<enc<<","<<dec<<","<<dt<<","<<up<<","<<down<<","<<err<<","<<recv->GetLevel()<<endl;
            }
            continue;
        }
        q.w=mat(f,H,q.d);q.bias=mat(f,1,H)[0];q.coef=mat(f,q.n,1+q.deg*H);
        bool factored=q.deg==6,split=false;
        Mat alpha,second;
        if(factored){alpha=mat(f,q.deg,H);second=mat(f,q.n,H);}
        // Each row stores one [constant, H linear, H quadratic, ...] score polynomial.
        // Slot d*H*B+h*B+r carries x_r[d]. The first sum replicates z_h across d.
        Vec w(S),bias(S),outbias(S);
        for(int i=0;i<S;i++){
            int a=i/(B*H),h=(i/B)%H;w[i]=a<q.d?q.w[h][a]:0;bias[i]=q.bias[h];
            if(i/B<q.n)outbias[i]=q.coef[i/B][0];
        }
        auto ptw=cc->MakeCKKSPackedPlaintext(w);
        map<pair<int,int>,Plaintext> masks;
        Plaintext pb,po;
        emit(q.name);
        for(int b=-1;b<batches;b++){

            auto in=receive(up);
            auto z=cc->EvalMult(in,ptw);
            for(int step=H*B;step<S;step*=2) z=cc->EvalAdd(z,cc->EvalRotate(z,step));
            if(b<0)pb=cc->MakeCKKSPackedPlaintext(bias,z->GetNoiseScaleDeg(),z->GetLevel());
            z=cc->EvalAdd(z,pb);
            vector<CT> powers(q.deg+1);powers[1]=z;
            for(int p=2;p<=q.deg;p++)powers[p]=p%2?cc->EvalMult(powers[p/2],powers[p/2+1]):cc->EvalSquare(powers[p/2]);
            if(factored){
                CT shared;
                for(int p=1;p<=q.deg;p++){
                    auto key=make_pair(p,-1);
                    if(b<0){
                        Vec mask(S);
                        for(int i=0;i<S;i++)mask[i]=alpha[p-1][(i/B)%H];
                        masks[key]=cc->MakeCKKSPackedPlaintext(mask,1,powers[p]->GetLevel());
                    }
                    auto term=cc->EvalMult(powers[p],masks[key]);
                    shared=shared?cc->EvalAdd(shared,term):term;
                }
                powers[1]=shared;
            }
            int last=split?0:(factored?1:q.deg);
            // Compact variant, at most 64 scores x 16 hidden x 16 inputs.
            // Only hidden lane zero survives masking, so partial sums cannot be decoded.
            if(q.n>64 || split) return 4;
            CT out;
            for(int p=1;p<=last;p++){
                auto key=make_pair(p,0);
                if(b<0){
                    Vec mask(S);
                    for(int i=0;i<q.n*B*H;i++){
                        int row=i/(B*H),h=(i/B)%H;
                        mask[i]=factored?second[row][h]:q.coef[row][1+(p-1)*H+h];
                    }
                    masks[key]=cc->MakeCKKSPackedPlaintext(mask,1,powers[p]->GetLevel());
                }
                auto term=cc->EvalMult(powers[p],masks[key]);
                out=out?cc->EvalAdd(out,term):term;
            }
            for(int step=B;step<B*H;step*=2)out=cc->EvalAdd(out,cc->EvalRotate(out,step));
            if(b<0){
                Vec keep(S), offset(S);
                for(int i=0;i<q.n;i++)for(int r=0;r<B;r++){
                    keep[i*B*H+r]=1;offset[i*B*H+r]=q.coef[i][0];
                }
                masks[{0,0}]=cc->MakeCKKSPackedPlaintext(keep,1,out->GetLevel());
                outbias=offset;
            }
            out=cc->EvalMult(out,masks[{0,0}]);
            if(b<0)po=cc->MakeCKKSPackedPlaintext(outbias,out->GetNoiseScaleDeg(),out->GetLevel());
            out=cc->EvalAdd(out,po);

            if(towers)out=cc->Compress(out,towers);
            transmit(out);
        }
    }
}

// OpenFHE local CKKS pilot. No sockets. Timings exclude setup and offline encoding.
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
CT copywire(CT x,size_t& bytes){
    stringstream ss(ios::in|ios::out|ios::binary);
    Serial::Serialize(x,ss,SerType::BINARY);bytes=ss.tellp();CT y;
    Serial::Deserialize(y,ss,SerType::BINARY);return y;
}
int main(int argc,char** argv) {
    if(argc<4) return 1;
    int depth=stoi(argv[1]),scale=stoi(argv[2]);
    CCParams<CryptoContextCKKSRNS> pr;
    pr.SetMultiplicativeDepth(depth);pr.SetScalingModSize(scale);pr.SetFirstModSize(60);
    pr.SetBatchSize(S); pr.SetRingDim(2*S); pr.SetSecurityLevel(HEStd_128_classic);
    pr.SetScalingTechnique(FLEXIBLEAUTO);
    auto cc=GenCryptoContext(pr);
    cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);
    auto kp=cc->KeyGen();cc->EvalMultKeyGen(kp.secretKey);
    vector<int32_t> rotations;
    for(int k:{1,2,3,4,5,6,7,8,16,24,32,40,48,56}) rotations.push_back(B*k);
    for(int k=H*B;k<S;k*=2) rotations.push_back(k);
    cc->EvalRotateKeyGen(kp.secretKey,rotations);
    cout<<"case,depth,scale,b,outputs,blocks,batch,encrypt_s,upload_s,eval_s,download_s,decrypt_s,total_s,up_bytes,down_bytes,max_abs_error,level"<<endl;
    for(int ai=3;ai<argc;ai++){
        ifstream f(argv[ai]); Case q; int batches;
        if(!(f>>q.name>>q.d>>q.n>>q.deg>>batches)||q.n*B>S||q.d>16) return 2;
        q.w=mat(f,H,q.d);q.bias=mat(f,1,H)[0];q.coef=mat(f,q.n,1+q.deg*H);
        q.x=mat(f,batches*B,q.d);q.truth=mat(f,batches*B,q.n);
        if(q.deg!=2)return 2;
        ofstream decoded(q.name+".decoded");decoded<<setprecision(17);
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
        for(int b=-1;b<batches;b++){
            auto t=Clk::now();auto prev=t;
            Vec x(S);
            for(int i=0;i<S;i++)if(i/(B*H)<q.d)x[i]=q.x[max(b,0)*B+i%B][i/(B*H)];
            auto ct=cc->Encrypt(kp.publicKey,cc->MakeCKKSPackedPlaintext(x));
            double enc=sec(prev);prev=Clk::now();
            size_t up,down;auto in=copywire(ct,up);double tx=sec(prev);prev=Clk::now();
            auto z=cc->EvalMult(in,ptw);
            for(int step=H*B;step<S;step*=2) z=cc->EvalAdd(z,cc->EvalRotate(z,step));
            if(b<0)pb=cc->MakeCKKSPackedPlaintext(bias,z->GetNoiseScaleDeg(),z->GetLevel());
            z=cc->EvalAdd(z,pb);
            vector<CT> powers(q.deg+1);powers[1]=z;
            for(int p=2;p<=q.deg;p++)powers[p]=p%2?cc->EvalMult(powers[p/2],powers[p/2+1]):cc->EvalSquare(powers[p/2]);
            int last=q.deg;
            // Baby-step/giant-step diagonal evaluation. Input preactivations repeat
            // every 64 lanes. Accumulate powers before each 8-lane giant step.
            vector<vector<CT>> baby(q.deg+1, vector<CT>(8));
            for(int p=1;p<=last;p++)for(int j=0;j<8;j++)
                baby[p][j]=j?cc->EvalRotate(powers[p],B*j):powers[p];
            CT out;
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
            double ev=sec(prev);prev=Clk::now();
            auto recv=copywire(out,down);double rx=sec(prev);prev=Clk::now();
            Plaintext res;if(!cc->Decrypt(kp.secretKey,recv,&res).isValid)return 5;res->SetLength(q.n*B);
            auto vals=res->GetRealPackedValue();double dec=sec(prev);double dt=sec(t),err=0;
            for(int r=0;r<B;r++){
                for(int j=0;j<q.n;j++){
                    double v=vals[j*B+r];if(!isfinite(v))return 3;
                    err=max(err,abs(q.truth[max(b,0)*B+r][j]-v));
                    if(b>=0)decoded<<v<<" ";
                }
                if(b>=0)decoded<<"\n";
            }
            cout<<setprecision(10)<<q.name<<","<<depth<<","<<scale<<","<<B<<","<<q.n<<",1,"<<b<<","<<enc<<","<<tx<<","<<ev<<","<<rx<<","<<dec<<","<<dt<<","<<up<<","<<down<<","<<err<<","<<out->GetLevel()<<endl;
        }
    }
}

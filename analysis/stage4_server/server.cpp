// Stage 4 warm CKKS service harness (local, single process, single thread).
//
// Extends the starter harness (SelectiveHE/cpp/main.cpp) for warm runs only:
//   * one CKKS context + key pair per profile, built ONCE at start-up (cold setup timed separately);
//   * then a line protocol on stdin:  RUN <fast|precise> <inputs.txt> <result.json>  |  QUIT
//   * per batch: pack -> encode+encrypt (client) -> serialize/deserialize inputs (client->server) ->
//     evaluate (server) -> serialize/deserialize outputs (server->client) -> decrypt+decode (client).
// Security settings are identical to the starter: HEStd_128_classic, FLEXIBLEAUTO, automatic ring
// dimension, requested depth/scale/first-modulus from configs/he_{fast,precise}.json. Nothing is forced.
// Evaluation consumes the DESERIALIZED ciphertexts, so the transfer encoding is on the measured path.
// No network is involved; serialized sizes are bytes that WOULD cross a link (no network latency claim).
// Evidence: EMPIRICAL_HE (observed scores) and measured cost; formal eta is not validated.
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <sys/resource.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;
using CT = Ciphertext<DCRTPoly>;
using Dense = std::vector<std::vector<double>>;

namespace {
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::string token(std::istream& in) {
    std::string v;
    if (!(in >> v)) throw std::runtime_error("unexpected end of file");
    return v;
}
double number(std::istream& in) {
    std::istringstream p(token(in));
    p.imbue(std::locale::classic());
    double v;
    if (!(p >> v) || !p.eof() || !std::isfinite(v)) throw std::runtime_error("bad number");
    return v;
}
std::vector<double> vec(std::istream& in, size_t n) { std::vector<double> v(n); for (auto& x : v) x = number(in); return v; }
Dense mat(std::istream& in, size_t r, size_t c) { Dense m; for (size_t i = 0; i < r; ++i) m.push_back(vec(in, c)); return m; }

struct Model { uint32_t d, h, k, degree; Dense w1, w2, coeff; std::vector<double> b1, b2; };
Model read_model(const std::string& path) {
    std::ifstream in(path); in.imbue(std::locale::classic());
    if (!in || token(in) != "SELECTIVE_HE_MLP_V1") throw std::runtime_error("bad model file " + path);
    Model m;
    m.d = std::stoul(token(in)); m.h = std::stoul(token(in)); m.k = std::stoul(token(in)); m.degree = std::stoul(token(in));
    m.w1 = mat(in, m.h, m.d); m.b1 = vec(in, m.h); m.w2 = mat(in, m.k, m.h); m.b2 = vec(in, m.k);
    m.coeff = mat(in, m.h, m.degree + 1);
    return m;
}
long rss_kb() {
    std::ifstream s("/proc/self/statm"); long pages = 0, resident = 0; s >> pages >> resident;
    return resident * (sysconf(_SC_PAGESIZE) / 1024);
}
long peak_rss_kb() { struct rusage u; getrusage(RUSAGE_SELF, &u); return u.ru_maxrss; }

// Same arithmetic as the starter harness.
CT affine(CryptoContext<DCRTPoly> cc, const std::vector<CT>& x, const std::vector<double>& w, double b) {
    CT v;
    for (size_t j = 0; j < w.size(); ++j) {
        if (w[j] == 0.0) continue;
        auto t = cc->EvalMult(x[j], w[j]);
        v = v ? cc->EvalAdd(v, t) : t;
    }
    if (!v) v = cc->EvalMult(x.at(0), 0.0);
    if (b != 0.0) v = cc->EvalAdd(v, b);
    return v;
}
CT poly(CryptoContext<DCRTPoly> cc, const CT& x, std::vector<double> c) {
    while (c.size() > 1 && c.back() == 0.0) c.pop_back();
    if (c.size() <= 2) {
        auto v = cc->EvalMult(x, c.size() == 2 ? c[1] : 0.0);
        return c[0] == 0.0 ? v : cc->EvalAdd(v, c[0]);
    }
    return cc->EvalPoly(x, c);
}
template <typename T> std::string ser(const T& obj) {
    std::ostringstream s(std::ios::out | std::ios::binary); Serial::Serialize(obj, s, SerType::BINARY); return s.str();
}
CT deser(const std::string& bytes) {
    std::istringstream s(bytes, std::ios::in | std::ios::binary); CT ct; Serial::Deserialize(ct, s, SerType::BINARY);
    if (!ct) throw std::runtime_error("ciphertext deserialization failed");
    return ct;
}

struct Profile {
    std::string name; Model m; uint32_t depth, scale, first, slots;
    CryptoContext<DCRTPoly> cc; KeyPair<DCRTPoly> kp;
    std::map<std::string, double> setup; std::map<std::string, size_t> key_bytes;
    std::vector<uint32_t> chain; uint32_t ring = 0, qbits = 0;
};

void setup(Profile& p) {
    auto t = Clock::now();
    CCParams<CryptoContextCKKSRNS> par;
    par.SetMultiplicativeDepth(p.depth); par.SetScalingModSize(p.scale); par.SetFirstModSize(p.first);
    par.SetBatchSize(p.slots); par.SetScalingTechnique(FLEXIBLEAUTO); par.SetSecurityLevel(HEStd_128_classic);
    p.cc = GenCryptoContext(par);
    p.cc->Enable(PKE); p.cc->Enable(KEYSWITCH); p.cc->Enable(LEVELEDSHE); p.cc->Enable(ADVANCEDSHE);
    if (p.slots > p.cc->GetRingDimension() / 2) throw std::runtime_error("slots exceed capacity");
    p.setup["context"] = since(t);
    t = Clock::now();
    p.kp = p.cc->KeyGen();
    if (!p.kp.good()) throw std::runtime_error("keygen failed");
    p.cc->EvalMultKeyGen(p.kp.secretKey);
    p.setup["key_generation"] = since(t);
    t = Clock::now();
    p.key_bytes["context"] = ser(p.cc).size();
    p.key_bytes["public_key"] = ser(p.kp.publicKey).size();
    std::ostringstream ek(std::ios::out | std::ios::binary);
    if (!p.cc->SerializeEvalMultKey(ek, SerType::BINARY, p.kp.secretKey->GetKeyTag()))
        throw std::runtime_error("eval key serialization failed");
    p.key_bytes["evaluation_mult_keys"] = ek.str().size();
    p.setup["key_serialization"] = since(t);
    p.ring = p.cc->GetRingDimension(); p.qbits = p.cc->GetModulus().GetLengthForBase(2);
    for (const auto& tw : p.cc->GetCryptoParameters()->GetElementParams()->GetParams())
        p.chain.push_back(tw->GetModulus().GetLengthForBase(2));
}

std::string json_map(const std::map<std::string, double>& m) {
    std::ostringstream o; o.imbue(std::locale::classic()); o << std::setprecision(17) << '{'; bool f = true;
    for (auto& kv : m) { if (!f) o << ','; f = false; o << '"' << kv.first << "\":" << kv.second; }
    o << '}'; return o.str();
}
std::string json_smap(const std::map<std::string, size_t>& m) {
    std::ostringstream o; o << '{'; bool f = true;
    for (auto& kv : m) { if (!f) o << ','; f = false; o << '"' << kv.first << "\":" << kv.second; }
    o << '}'; return o.str();
}
std::string params_json(const Profile& p) {
    std::ostringstream o;
    o << "{\"security_level\":\"HEStd_128_classic\",\"scaling_technique\":\"FLEXIBLEAUTO\","
      << "\"ring_dimension_source\":\"OpenFHE_automatic\",\"requested_multiplicative_depth\":" << p.depth
      << ",\"requested_scaling_modulus_bits\":" << p.scale << ",\"requested_first_modulus_bits\":" << p.first
      << ",\"ring_dimension\":" << p.ring << ",\"ciphertext_modulus_bits\":" << p.qbits
      << ",\"batch_slots\":" << p.slots << ",\"rns_modulus_bits\":[";
    for (size_t i = 0; i < p.chain.size(); ++i) { if (i) o << ','; o << p.chain[i]; }
    o << "]}";
    return o.str();
}

void run_batch(Profile& p, const std::string& in_path, const std::string& out_path) {
    std::map<std::string, double> t; std::map<std::string, size_t> bytes;
    const auto t_all = Clock::now();
    // client: read + pack (feature-major, samples in slots)
    auto t0 = Clock::now();
    std::ifstream in(in_path); in.imbue(std::locale::classic());
    if (!in) throw std::runtime_error("cannot read inputs");
    const size_t n = std::stoul(token(in)), d = std::stoul(token(in));
    if (d != p.m.d || n < 1 || n > p.slots) throw std::runtime_error("inputs do not fit model/slots");
    Dense x = mat(in, n, d);
    std::vector<std::vector<double>> packed(d, std::vector<double>(p.slots, 0.0));
    for (size_t i = 0; i < n; ++i) for (size_t j = 0; j < d; ++j) packed[j][i] = x[i][j];
    t["client_read_pack"] = since(t0);
    // client: encode + encrypt
    t0 = Clock::now();
    std::vector<CT> enc;
    for (size_t j = 0; j < d; ++j) enc.push_back(p.cc->Encrypt(p.kp.publicKey, p.cc->MakeCKKSPackedPlaintext(packed[j])));
    t["client_encode_encrypt"] = since(t0);
    // client serializes, server deserializes
    t0 = Clock::now();
    std::vector<std::string> wire_in; size_t in_bytes = 0;
    for (auto& c : enc) { wire_in.push_back(ser(c)); in_bytes += wire_in.back().size(); }
    t["client_serialize_inputs"] = since(t0);
    enc.clear();
    t0 = Clock::now();
    std::vector<CT> sin; for (auto& w : wire_in) sin.push_back(deser(w));
    t["server_deserialize_inputs"] = since(t0);
    wire_in.clear();
    // server: evaluate
    const auto te = Clock::now();
    t0 = Clock::now();
    std::vector<CT> hid;
    for (size_t j = 0; j < p.m.h; ++j) hid.push_back(affine(p.cc, sin, p.m.w1[j], p.m.b1[j]));
    t["server_first_affine"] = since(t0);
    t0 = Clock::now();
    for (size_t j = 0; j < p.m.h; ++j) hid[j] = poly(p.cc, hid[j], p.m.coeff[j]);
    t["server_activation_polynomial"] = since(t0);
    t0 = Clock::now();
    std::vector<CT> out;
    for (size_t k = 0; k < p.m.k; ++k) out.push_back(affine(p.cc, hid, p.m.w2[k], p.m.b2[k]));
    t["server_output_affine"] = since(t0);
    t["server_evaluate"] = since(te);
    // server serializes, client deserializes
    t0 = Clock::now();
    std::vector<std::string> wire_out; size_t out_bytes = 0;
    for (auto& c : out) { wire_out.push_back(ser(c)); out_bytes += wire_out.back().size(); }
    t["server_serialize_outputs"] = since(t0);
    t0 = Clock::now();
    std::vector<CT> cout_; for (auto& w : wire_out) cout_.push_back(deser(w));
    t["client_deserialize_outputs"] = since(t0);
    // client: decrypt + decode
    t0 = Clock::now();
    Dense scores(n, std::vector<double>(p.m.k));
    for (size_t k = 0; k < p.m.k; ++k) {
        Plaintext pt;
        if (!p.cc->Decrypt(p.kp.secretKey, cout_[k], &pt).isValid) throw std::runtime_error("invalid decryption");
        pt->SetLength(n);
        auto v = pt->GetCKKSPackedValue();
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(v[i].real())) throw std::runtime_error("nonfinite score");
            scores[i][k] = v[i].real();
        }
    }
    t["client_decrypt_decode"] = since(t0);
    t["harness_total"] = since(t_all);
    bytes["input_ciphertexts_total"] = in_bytes; bytes["output_ciphertexts_total"] = out_bytes;
    std::ostringstream o; o.imbue(std::locale::classic()); o << std::setprecision(17);
    o << "{\"schema\":\"stage4-warm-batch-v1\",\"status\":\"ok\",\"profile\":\"" << p.name << "\",\"n_samples\":" << n
      << ",\"execution_evidence\":\"EMPIRICAL_HE\",\"formal_eta_validated\":false,\"network_measured\":false"
      << ",\"parameters\":" << params_json(p) << ",\"timings_seconds\":" << json_map(t)
      << ",\"serialized_bytes\":" << json_smap(bytes) << ",\"rss_kb\":" << rss_kb() << ",\"peak_rss_kb\":" << peak_rss_kb()
      << ",\"scores\":[";
    for (size_t i = 0; i < n; ++i) {
        if (i) { o << ','; }
        o << '[';
        for (size_t k = 0; k < p.m.k; ++k) { if (k) { o << ','; } o << scores[i][k]; }
        o << ']';
    }
    o << "]}\n";
    std::ofstream f(out_path, std::ios::trunc);
    if (!f || !(f << o.str())) throw std::runtime_error("cannot write result");
}
}  // namespace

int main(int argc, char* argv[]) {
    // server --fast MODEL DEPTH SCALE FIRST --precise MODEL DEPTH SCALE FIRST --slots S
    try {
        Profile fp, pp; fp.name = "fast"; pp.name = "precise"; uint32_t slots = 0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--fast" || a == "--precise") && i + 4 < argc) {
                Profile& p = a == "--fast" ? fp : pp;
                p.m = read_model(argv[i + 1]); p.depth = std::stoul(argv[i + 2]);
                p.scale = std::stoul(argv[i + 3]); p.first = std::stoul(argv[i + 4]); i += 4;
            } else if (a == "--slots" && i + 1 < argc) { slots = std::stoul(argv[++i]); }
            else throw std::runtime_error("usage: --fast M D S F --precise M D S F --slots N");
        }
        if (!slots || (slots & (slots - 1))) throw std::runtime_error("slots must be a power of two");
        fp.slots = pp.slots = slots;
        const long rss0 = rss_kb();
        setup(fp); const long rss_fast = rss_kb();
        setup(pp); const long rss_both = rss_kb();
        std::cout << std::setprecision(17) << "{\"event\":\"ready\",\"setup_seconds\":{\"fast\":" << json_map(fp.setup)
                  << ",\"precise\":" << json_map(pp.setup) << "},\"key_bytes\":{\"fast\":" << json_smap(fp.key_bytes)
                  << ",\"precise\":" << json_smap(pp.key_bytes) << "},\"parameters\":{\"fast\":" << params_json(fp)
                  << ",\"precise\":" << params_json(pp) << "},\"rss_kb\":{\"start\":" << rss0 << ",\"after_fast_setup\":"
                  << rss_fast << ",\"after_both_setups\":" << rss_both << "},\"openfhe_version\":\"" << SELECTIVE_HE_OPENFHE_VERSION
                  << "\",\"openmp\":\"" << SELECTIVE_HE_OPENFHE_OPENMP << "\"}" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream s(line); std::string cmd; s >> cmd;
            if (cmd == "QUIT") break;
            if (cmd != "RUN") { std::cout << "ERROR unknown command" << std::endl; continue; }
            std::string prof, ip, op; s >> prof >> ip >> op;
            try {
                run_batch(prof == "fast" ? fp : (prof == "precise" ? pp : throw std::runtime_error("profile")), ip, op);
                std::cout << "DONE " << op << std::endl;
            } catch (const std::exception& e) {
                std::ofstream f(op, std::ios::trunc);
                f << "{\"schema\":\"stage4-warm-batch-v1\",\"status\":\"error\",\"message\":\"" << e.what() << "\"}\n";
                std::cout << "FAILED " << op << std::endl;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "stage4_server: " << e.what() << '\n';
        return 1;
    }
}

// Local CKKS functional harness. Both roles coexist in this process.
// This measures real OpenFHE operations, not a deployed private-inference service.
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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
using DenseValues = std::vector<std::vector<double>>;

namespace {
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
std::string quoted(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}
uint32_t integer(const std::string& text, uint32_t lower, uint32_t upper, const char* label) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string(label) + " must be an unsigned integer");
    const auto n = std::stoull(text);
    if (n < lower || n > upper) throw std::runtime_error(std::string(label) + " outside supported range");
    return static_cast<uint32_t>(n);
}
std::string token(std::istream& in, const char* label) {
    std::string value;
    if (!(in >> value)) throw std::runtime_error(std::string("Missing ") + label);
    return value;
}
double number(std::istream& in) {
    const auto text = token(in, "finite numerical value");
    std::istringstream parser(text);
    parser.imbue(std::locale::classic());
    double value;
    if (!(parser >> value) || !parser.eof() || !std::isfinite(value))
        throw std::runtime_error("Invalid finite decimal token: " + text);
    return value;
}
void end_of_file(std::istream& in) {
    std::string extra;
    if (in >> extra) throw std::runtime_error("Unexpected trailing token: " + extra);
}
std::vector<double> read_vector(std::istream& in, size_t n) {
    std::vector<double> values(n);
    for (auto& value : values) value = number(in);
    return values;
}
DenseValues read_matrix(std::istream& in, size_t rows, size_t cols) {
    DenseValues values;
    values.reserve(rows);
    for (size_t i = 0; i < rows; ++i) values.push_back(read_vector(in, cols));
    return values;
}
struct Model {
    uint32_t d, h, k, degree;
    DenseValues w1, w2, coefficients;
    std::vector<double> b1, b2;
};
Model read_model(const std::string& path) {
    std::ifstream in(path);
    in.imbue(std::locale::classic());
    if (!in) throw std::runtime_error("Cannot read model file");
    if (token(in, "model magic") != "SELECTIVE_HE_MLP_V1") throw std::runtime_error("Unsupported model format");
    Model m;
    m.d = integer(token(in, "input dimension"), 1, 4096, "input dimension");
    m.h = integer(token(in, "hidden dimension"), 1, 4096, "hidden dimension");
    m.k = integer(token(in, "class count"), 2, 4096, "class count");
    m.degree = integer(token(in, "polynomial degree"), 0, 64, "polynomial degree");
    if (uint64_t(m.h) * (m.d + m.k + m.degree + 2) > (1u << 24))
        throw std::runtime_error("Model exceeds functional-harness allocation limit");
    m.w1 = read_matrix(in, m.h, m.d);
    m.b1 = read_vector(in, m.h);
    m.w2 = read_matrix(in, m.k, m.h);
    m.b2 = read_vector(in, m.k);
    m.coefficients = read_matrix(in, m.h, m.degree + 1);
    end_of_file(in);
    return m;
}
DenseValues read_inputs(const std::string& path, uint32_t expected_d) {
    std::ifstream in(path);
    in.imbue(std::locale::classic());
    if (!in) throw std::runtime_error("Cannot read input file");
    const auto n = integer(token(in, "sample count"), 1, 65536, "sample count");
    const auto d = integer(token(in, "input dimension"), 1, 4096, "input dimension");
    if (d != expected_d) throw std::runtime_error("Input/model dimension mismatch");
    if (uint64_t(n) * d > (1u << 24)) throw std::runtime_error("Inputs exceed allocation limit");
    auto values = read_matrix(in, n, d);
    end_of_file(in);
    return values;
}
template <typename T> size_t serialized_bytes(const T& object) {
    std::ostringstream stream(std::ios::out | std::ios::binary);
    Serial::Serialize(object, stream, SerType::BINARY);
    return stream.str().size();
}
// Each feature is one ciphertext; samples occupy slots. All weights are public
// to the evaluator. A zero row still produces a valid ciphertext.
CT affine(CryptoContext<DCRTPoly> cc, const std::vector<CT>& inputs,
          const std::vector<double>& weights, double bias) {
    CT value;
    for (size_t j = 0; j < weights.size(); ++j) {
        if (weights[j] == 0.0) continue;
        auto term = cc->EvalMult(inputs[j], weights[j]);
        value = value ? cc->EvalAdd(value, term) : term;
    }
    if (!value) value = cc->EvalMult(inputs.at(0), 0.0);
    if (bias != 0.0) value = cc->EvalAdd(value, bias);
    return value;
}
CT polynomial(CryptoContext<DCRTPoly> cc, const CT& input, std::vector<double> coefficients) {
    while (coefficients.size() > 1 && coefficients.back() == 0.0) coefficients.pop_back();
    if (coefficients.size() <= 2) {
        auto value = cc->EvalMult(input, coefficients.size() == 2 ? coefficients[1] : 0.0);
        return coefficients[0] == 0.0 ? value : cc->EvalAdd(value, coefficients[0]);
    }
    return cc->EvalPoly(input, coefficients);
}
void numeric_matrix(std::ostream& out, const DenseValues& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << '[';
        for (size_t j = 0; j < values[i].size(); ++j) {
            if (j) out << ',';
            if (!std::isfinite(values[i][j])) throw std::runtime_error("Nonfinite decoded score");
            out << values[i][j];
        }
        out << ']';
    }
    out << ']';
}
void error_result(const std::string& path, const std::string& message) {
    if (path.empty()) return;
    std::ofstream out(path, std::ios::trunc);
    if (out) out << "{\"schema\":\"selective-he/openfhe-v1\",\"status\":\"error\",\"message\":"
                 << quoted(message) << "}\n";
}
}  // namespace

int main(int argc, char* argv[]) {
    std::string output_path;
    // Find the output path even if a later option is invalid, so stale success
    // files are replaced by an explicit error record on ordinary failures.
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--output") output_path = argv[i + 1];
    try {
        std::map<std::string, std::string> args;
        const std::vector<std::string> names = {"--model", "--inputs", "--output", "--depth",
            "--scale-bits", "--first-mod-bits", "--batch-size"};
        for (int i = 1; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--help") {
                std::cout << "selective_he_openfhe --model FILE --inputs FILE --output FILE "
                             "[--depth 8] [--scale-bits 40] [--first-mod-bits 60] [--batch-size POWER_OF_TWO]\n"
                             "Security: HEStd_128_classic, automatic ring dimension, FLEXIBLEAUTO. "
                             "Local functional harness only.\n";
                return 0;
            }
            if (std::find(names.begin(), names.end(), name) == names.end() || i + 1 >= argc)
                throw std::runtime_error("Unknown/missing option: " + name);
            if (!args.emplace(name, argv[++i]).second) throw std::runtime_error("Duplicate option: " + name);
        }
        for (const auto& required : {"--model", "--inputs", "--output"})
            if (!args.count(required)) throw std::runtime_error(std::string("Missing required option ") + required);
        const auto depth = integer(args.count("--depth") ? args.at("--depth") : "8", 1, 32, "depth");
        const auto scale_bits = integer(args.count("--scale-bits") ? args.at("--scale-bits") : "40", 20, 59, "scale bits");
        const auto first_bits = integer(args.count("--first-mod-bits") ? args.at("--first-mod-bits") : "60", 20, 60, "first modulus bits");
        if (first_bits < scale_bits) throw std::runtime_error("First modulus must be at least scaling modulus size");
        const auto overall_start = Clock::now();
        const auto model = read_model(args.at("--model"));
        const auto inputs = read_inputs(args.at("--inputs"), model.d);
        uint32_t batch = 8;
        while (batch < inputs.size()) batch *= 2;
        if (args.count("--batch-size")) batch = integer(args.at("--batch-size"), 1, 65536, "batch size");
        if ((batch & (batch - 1)) || batch < inputs.size())
            throw std::runtime_error("Batch size must be a power of two and at least the sample count");

        std::map<std::string, double> timings;
        auto start = Clock::now();
        CCParams<CryptoContextCKKSRNS> parameters;
        parameters.SetMultiplicativeDepth(depth);
        parameters.SetScalingModSize(scale_bits);
        parameters.SetFirstModSize(first_bits);
        parameters.SetBatchSize(batch);
        parameters.SetScalingTechnique(FLEXIBLEAUTO);
        parameters.SetSecurityLevel(HEStd_128_classic);
        auto cc = GenCryptoContext(parameters);  // No user-set/insecure ring dimension.
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        if (batch > cc->GetRingDimension() / 2) throw std::runtime_error("Batch exceeds actual CKKS slot capacity");
        timings["context"] = elapsed(start);

        start = Clock::now();
        const auto keypair = cc->KeyGen();
        if (!keypair.good()) throw std::runtime_error("Key generation failed");
        cc->EvalMultKeyGen(keypair.secretKey);
        timings["key_generation"] = elapsed(start);

        start = Clock::now();
        std::vector<CT> encrypted_inputs;
        for (size_t j = 0; j < model.d; ++j) {
            std::vector<double> packed(batch, 0.0);
            for (size_t i = 0; i < inputs.size(); ++i) packed[i] = inputs[i][j];
            encrypted_inputs.push_back(cc->Encrypt(keypair.publicKey, cc->MakeCKKSPackedPlaintext(packed)));
        }
        timings["encode_encrypt"] = elapsed(start);

        const auto evaluation_start = Clock::now();
        start = Clock::now();
        std::vector<CT> hidden;
        for (size_t j = 0; j < model.h; ++j) hidden.push_back(affine(cc, encrypted_inputs, model.w1[j], model.b1[j]));
        timings["first_affine"] = elapsed(start);
        start = Clock::now();
        for (size_t j = 0; j < model.h; ++j) hidden[j] = polynomial(cc, hidden[j], model.coefficients[j]);
        timings["activation_polynomial"] = elapsed(start);
        start = Clock::now();
        std::vector<CT> encrypted_outputs;
        for (size_t k = 0; k < model.k; ++k)
            encrypted_outputs.push_back(affine(cc, hidden, model.w2[k], model.b2[k]));
        timings["output_affine"] = elapsed(start);
        timings["evaluate"] = elapsed(evaluation_start);

        start = Clock::now();
        DenseValues scores(inputs.size(), std::vector<double>(model.k));
        double max_imaginary = 0.0;
        for (size_t k = 0; k < model.k; ++k) {
            Plaintext decoded;
            const auto decrypt_result = cc->Decrypt(keypair.secretKey, encrypted_outputs[k], &decoded);
            if (!decrypt_result.isValid) throw std::runtime_error("OpenFHE reported invalid decryption");
            decoded->SetLength(inputs.size());
            const auto values = decoded->GetCKKSPackedValue();
            if (values.size() < inputs.size()) throw std::runtime_error("Decoded slot count is too small");
            for (size_t i = 0; i < inputs.size(); ++i) {
                if (!std::isfinite(values[i].real()) || !std::isfinite(values[i].imag()))
                    throw std::runtime_error("Nonfinite decoded score");
                scores[i][k] = values[i].real();
                max_imaginary = std::max(max_imaginary, std::abs(values[i].imag()));
            }
        }
        timings["decrypt_decode"] = elapsed(start);

        start = Clock::now();
        const size_t context_bytes = serialized_bytes(cc);
        const size_t public_key_bytes = serialized_bytes(keypair.publicKey);
        std::ostringstream evaluation_key_stream(std::ios::out | std::ios::binary);
        if (!cc->SerializeEvalMultKey(evaluation_key_stream, SerType::BINARY, keypair.secretKey->GetKeyTag()))
            throw std::runtime_error("Evaluation-key serialization failed");
        const size_t evaluation_key_bytes = evaluation_key_stream.str().size();
        std::vector<size_t> input_bytes, output_bytes;
        size_t total_input_bytes = 0, total_output_bytes = 0;
        for (const auto& ct : encrypted_inputs) { input_bytes.push_back(serialized_bytes(ct)); total_input_bytes += input_bytes.back(); }
        for (const auto& ct : encrypted_outputs) { output_bytes.push_back(serialized_bytes(ct)); total_output_bytes += output_bytes.back(); }
        timings["serialization_measurement"] = elapsed(start);
        timings["process_work_total"] = elapsed(overall_start);

        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "{\"schema\":\"selective-he/openfhe-v1\",\"status\":\"ok\","
            << "\"execution_scope\":\"single_process_local_functional_harness\","
            << "\"execution_evidence\":\"EMPIRICAL_HE\",\"formal_eta_validated\":false,"
            << "\"openfhe_version\":" << quoted(SELECTIVE_HE_OPENFHE_VERSION) << ','
            << "\"build\":{\"compiler\":" << quoted(__VERSION__)
            << ",\"openmp\":" << quoted(SELECTIVE_HE_OPENFHE_OPENMP)
            << ",\"native_integer_bits\":" << quoted(SELECTIVE_HE_OPENFHE_NATIVE_SIZE) << "},"
            << "\"n_samples\":" << inputs.size() << ",\"n_features\":" << model.d
            << ",\"hidden_units\":" << model.h << ",\"n_classes\":" << model.k
            << ",\"polynomial_degree\":" << model.degree << ','
            << "\"parameters\":{\"security_level\":\"HEStd_128_classic\","
            << "\"scaling_technique\":\"FLEXIBLEAUTO\",\"ring_dimension_source\":\"OpenFHE_automatic\","
            << "\"requested_multiplicative_depth\":" << depth
            << ",\"requested_scaling_modulus_bits\":" << scale_bits
            << ",\"requested_first_modulus_bits\":" << first_bits
            << ",\"ring_dimension\":" << cc->GetRingDimension()
            << ",\"ciphertext_modulus_bits\":" << cc->GetModulus().GetLengthForBase(2)
            << ",\"batch_size\":" << batch << ",\"maximum_slots\":" << cc->GetRingDimension() / 2
            << ",\"actual_rns_modulus_bits\":[";
        const auto& towers = cc->GetCryptoParameters()->GetElementParams()->GetParams();
        for (size_t i = 0; i < towers.size(); ++i) {
            if (i) out << ',';
            out << towers[i]->GetModulus().GetLengthForBase(2);
        }
        out << "]},\"packing\":{\"layout\":\"feature_major_samples_in_slots\","
            << "\"input_ciphertexts\":" << encrypted_inputs.size()
            << ",\"output_ciphertexts\":" << encrypted_outputs.size()
            << ",\"rotation_keys\":0,\"rotations\":0,\"used_slots\":" << inputs.size()
            << ",\"padding_slots\":" << batch - inputs.size() << "},\"timings_seconds\":{";
        bool first = true;
        for (const auto& item : timings) {
            if (!first) out << ',';
            first = false;
            out << quoted(item.first) << ':' << item.second;
        }
        out << "},\"serialized_bytes\":{\"context\":" << context_bytes
            << ",\"public_key\":" << public_key_bytes << ",\"evaluation_mult_keys\":" << evaluation_key_bytes
            << ",\"input_ciphertexts_total\":" << total_input_bytes
            << ",\"output_ciphertexts_total\":" << total_output_bytes
            << ",\"secret_key_saved\":false,\"network_measured\":false,"
            << "\"semantics\":\"separately_serialized_OpenFHE_objects_context_may_repeat\",\"input_each\":[";
        for (size_t i = 0; i < input_bytes.size(); ++i) { if (i) out << ','; out << input_bytes[i]; }
        out << "],\"output_each\":[";
        for (size_t i = 0; i < output_bytes.size(); ++i) { if (i) out << ','; out << output_bytes[i]; }
        out << "]},\"output_ciphertext_state\":[";
        for (size_t k = 0; k < encrypted_outputs.size(); ++k) {
            if (k) out << ',';
            const double factor = encrypted_outputs[k]->GetScalingFactor();
            if (!std::isfinite(factor) || factor <= 0) throw std::runtime_error("Invalid ciphertext scale");
            out << "{\"level\":" << encrypted_outputs[k]->GetLevel()
                << ",\"noise_scale_degree\":" << encrypted_outputs[k]->GetNoiseScaleDeg()
                << ",\"log2_scaling_factor\":" << std::log2(factor) << '}';
        }
        out << "],\"max_decoded_imaginary_abs\":" << max_imaginary << ",\"scores\":";
        numeric_matrix(out, scores);
        out << "}\n";
        std::ofstream file(args.at("--output"), std::ios::trunc);
        if (!file || !(file << out.str())) throw std::runtime_error("Could not write result JSON");
        std::cout << "OpenFHE completed: " << inputs.size() << " samples, N=" << cc->GetRingDimension()
                  << ", evaluation=" << timings.at("evaluate") << " s; result=" << args.at("--output") << '\n';
        return 0;
    } catch (const std::exception& exc) {
        error_result(output_path, exc.what());
        std::cerr << "selective_he_openfhe: " << exc.what() << '\n';
        return 1;
    }
}

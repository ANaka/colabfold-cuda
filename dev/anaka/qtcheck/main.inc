// Supplemental host checks for QT16. No graph capture or timing.
namespace qt16host {
using Words = std::vector<uint16_t>;
constexpr int channels = 48;
using F = Fixture;
constexpr size_t words = F::out_bytes / sizeof(uint16_t);
static_assert(words == 3840000 && F::width == F::heads * channels);

// A permutation of the 1000 live keys for each head, including all 40 live tail keys.
inline int selected(int h, int q) { return (37*q + 71*h + 19) % F::tokens; }

// Normal half in [1/16,1/8) by magnitude. Adjacent mantissas have a unique
// modular difference for each (sample,head). The intercept tags the key.
inline uint16_t value_bits(int s, int h, int k, int d) {
    const int group = s*F::heads + h;
    const int frac = (k + 13*group + (2*group+1)*d) & 1023;
    return (((group + k + d) & 1) << 15) | 0x2c00 | frac;
}

struct Extra {
    static bool known(F &f, Words &gold) {
        Words data(4*words, 0);  // Q, K and gate all zero
        float qb[F::width]{};
        for (int s = 0; s < F::samples; ++s)
            for (int k = 0; k < F::tokens; ++k)
                for (int c = 0; c < F::width; ++c)
                    data[(s*F::tokens+k)*F::pitch + 2*F::width + c] =
                        value_bits(s, c/channels, k, c%channels);

        // Code 0 selects one key. The remaining code-255 scores are 62 below zero.
        // Positions within each packed 16-byte group are indexed by logical key.
        constexpr int position[] = {0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15};
        std::vector<unsigned char> codes(f.bias.size, 255);
        for (int h = 0; h < F::heads; ++h)
            for (int q = 0; q < F::tokens; ++q) {
                const int k = selected(h, q);
                codes[(h*F::tokens+q)*F::stride8 + (k & ~15) + position[k & 15]] = 0;
            }
        if (!f.packed.upload(data.data()) || !f.offset.upload(qb) || !f.bias.upload(codes.data()))
            return false;

        // Independent of either kernel's output. Denominator entries are 1/256,
        // gate(0) is 1/2, so the answer is the selected V with exponent raised by 7.
        gold.clear();
        gold.reserve(words);
        for (int s = 0; s < F::samples; ++s)
            for (int q = 0; q < F::tokens; ++q)
                for (int h = 0; h < F::heads; ++h)
                    for (int d = 0; d < channels; ++d)
                        gold.push_back(value_bits(s, h, selected(h,q), d) + (7 << 10));
        return gold.size() == words;
    }

    static bool padding(F &f, unsigned char pad) {
        // Physical-to-logical order, including the eight interleaved padded keys.
        constexpr int key[] = {0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15};
        auto b = f.bias.original;
        int changed = 0;
        for (int row = 0; row < F::heads*F::tokens; ++row)
            for (int j = F::tokens & ~15; j < F::stride8; ++j) {
                if ((j & ~15) + key[j & 15] < F::tokens) continue;
                auto &x = b[row*F::stride8 + j];
                changed += x != pad;
                x = pad;
            }
        // The second pass always flips every padded byte from 255 to 0.
        const int count = F::heads * F::tokens * (F::stride8 - F::tokens);
        return (changed == count || (pad == 255 && changed == 0)) && f.bias.upload(b.data());
    }
};

bool run_case(const char *label, unsigned seed, bool known) {
    F f;
    Words gold, output(words);
    if (!f.setup(seed) || (known && !Extra::known(f, gold))) return false;
    for (int pad : {255, 0}) {
        if (!Extra::padding(f, pad) || !ok(cudaDeviceSynchronize(), "inputs ready")) return false;
        for (int pre = 0; pre < 2; ++pre) for (int alt = 0; alt < 2; ++alt) {
            std::printf("CHECK case=%s pad=%d pre=%d alt=%d\n", label, pad, pre, alt);
            if (!f.reset_output() || !f.clear_overflow() || !f.launch(alt, pre) ||
                !f.check_overflow() || !f.check_guards() ||
                !ok(cudaMemcpy(output.data(), f.out, F::out_bytes, cudaMemcpyDeviceToHost), "output"))
                return false;
            const bool first = !known && pad == 255 && !pre && !alt;
            if (!first && gold.size() != words) return false;
            size_t nonzero = 0;
            for (size_t i = 0; i < words; ++i) {
                const unsigned v = output[i];
                if ((v & 0x7c00) == 0x7c00 || (!first && gold[i] != v)) {
                    std::fprintf(stderr, "QT16 word=%zu got=%04x want=%04x\n",
                                 i, v, first ? 0u : unsigned(gold[i]));
                    return false;
                }
                nonzero += (v & 0x7fff) != 0;
            }
            if (nonzero <= words/2) return false;
            if (first) gold = output;  // frozen across both padding values
        }
    }
    if (!f.release()) return false;
    std::printf("PASS case=%s launches=8 words_per_launch=%zu\n", label, words);
    return true;
}
} // namespace qt16host

int main() {
    using namespace qt16host;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (!run_case("normal", F::normal_seed, false) ||
        !run_case("mask", F::mask_seed, false) ||
        !run_case("selected", F::normal_seed, true)) return 2;
    std::puts("PASS qtcheck cases=3 launches=24");
    return 0;
}

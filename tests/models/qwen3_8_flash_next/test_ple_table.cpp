#include "models/qwen3_8_flash_next/impl/ple_table.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace q38 = ninfer::models::qwen3_8_flash_next;

int main() {
    try {
        const std::array<std::int32_t, 6> tokens = {1, 2, 3, q38::kPleEosToken, 4, 5};
        std::array<q38::PleIds, tokens.size()> ids{};
        q38::compute_ple_ids(tokens, ids, q38::kPleHashControls125B);
        const std::array<q38::PleIds, tokens.size()> expected = {{
            {16121432, 28938500, 59087997, 73487090, 81148277, 104500129, 120276032, 149373875,
             176283436, 184305849, 216528839, 231080079, 257961536, 266068568, 289043455,
             305959965},
            {15220011, 32170723, 40646129, 76511807, 98682440, 106072663, 127158041, 141938523,
             170367010, 180520041, 210849650, 234005644, 252857364, 272068622, 291885712,
             311569748},
            {14605717, 24410875, 49313567, 72177428, 86060820, 104022010, 130963819, 146886202,
             161523077, 195939126, 219424565, 220811782, 248020141, 275228530, 284297999,
             309645223},
            {1040936, 20493796, 54629949, 79359381, 85142054, 114677089, 129861487, 151753631,
             160770146, 187379937, 207108329, 229509886, 243927029, 279402641, 291463027,
             313528485},
            {16786187, 37399507, 51447157, 75303773, 99642929, 108554057, 122668943, 142885423,
             178075680, 189995935, 213432942, 234309713, 243139806, 273195768, 283486804,
             316984683},
            {8807125, 30450454, 51272170, 64422588, 81408710, 113737508, 122230591, 146888097,
             162512814, 189149098, 215375741, 226808975, 243902281, 261355125, 280586077,
             317339594},
        }};
        if (ids != expected) { throw std::runtime_error("PLE n-gram IDs differ from oracle"); }

        // The hash-controls resource parser: the 125B constants encoded as the artifact
        // stores them (three int64 LE arrays) must parse back to the baked constants exactly,
        // so a resource-driven package and the baked 125B route resolve identically.
        auto put = [](std::vector<std::byte>& out, std::int64_t value) {
            const auto bits = std::bit_cast<std::uint64_t>(value);
            for (int byte = 0; byte < 8; ++byte) {
                out.push_back(static_cast<std::byte>((bits >> (8 * byte)) & 0xFF));
            }
        };
        std::vector<std::byte> resource;
        for (const auto value : q38::kPleHashControls125B.multipliers) { put(resource, value); }
        for (const auto value : q38::kPleHashControls125B.vocab_sizes) { put(resource, value); }
        for (const auto value : q38::kPleHashControls125B.offsets) { put(resource, value); }
        const auto parsed = q38::parse_ple_hash_controls(
            std::span<const std::byte>(resource), 320001536ULL);
        if (std::memcmp(&parsed, &q38::kPleHashControls125B, sizeof(parsed)) != 0) {
            throw std::runtime_error("PLE hash controls resource parses differently");
        }
        // A Qwen4-35B-shaped control set (smaller per-head vocab, offset heads) parses and
        // rejects a table too small for its last head.
        std::vector<std::byte> small;
        for (std::size_t index = 0; index < 3; ++index) { put(small, 12345678901234357LL + index); }
        for (std::size_t head = 0; head < 16; ++head) { put(small, 10000019LL + 4 * head); }
        std::int64_t offset = 0;
        std::array<std::int64_t, 16> small_offsets{};
        for (std::size_t head = 0; head < 16; ++head) {
            small_offsets[head] = offset;
            offset += 10000019LL + 4 * static_cast<std::int64_t>(head);
        }
        for (const auto value : small_offsets) { put(small, value); }
        const auto small_rows = static_cast<std::uint64_t>(offset);
        (void)q38::parse_ple_hash_controls(std::span<const std::byte>(small), small_rows);
        bool rejected = false;
        try {
            (void)q38::parse_ple_hash_controls(std::span<const std::byte>(small), small_rows - 1U);
        } catch (const ninfer::artifact::ArtifactError&) { rejected = true; }
        if (!rejected) { throw std::runtime_error("PLE hash head past the table rows accepted"); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

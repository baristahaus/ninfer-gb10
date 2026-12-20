#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

template <int Tokens, class Launch>
void dispatch_token_case(Launch&& launch) {
    constexpr int Warps = (Tokens + 3) / 4;
    launch.template operator()<Tokens, Warps>();
}

// Dispatches T in [1, 16] to a launch callable taking <Tokens, Warps>.
template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch, const char* op) {
    switch (tokens) {
#define NINFER_CONTEXT_ATTENTION_TOKEN_CASE(TOKENS)                                                \
    case TOKENS:                                                                                   \
        dispatch_token_case<TOKENS>(launch);                                                       \
        return
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(1);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(2);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(3);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(4);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(5);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(6);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(7);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(8);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(9);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(10);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(11);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(12);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(13);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(14);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(15);
        NINFER_CONTEXT_ATTENTION_TOKEN_CASE(16);
#undef NINFER_CONTEXT_ATTENTION_TOKEN_CASE
    default:
        throw std::invalid_argument(std::string(op) + ": unsupported T");
    }
}

} // namespace ninfer::ops::detail

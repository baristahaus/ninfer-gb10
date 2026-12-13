// Unit tests for the qwen3_8_flash_next compiled chat-template semantics: the
// Qwen4-35B-A3B tokenizer-compat class (terse effort lines, unconditional `<think>`
// assistant open, off-effort close, standalone tool blocks) and the unchanged
// 125B reasoning-effort class beside it.
#include "models/qwen3_8_flash_next/impl/frontend/chat_template.h"

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace fi = ninfer::models::qwen3_8_flash_next::frontend_internal;

#ifndef NINFER_SOURCE_DIR
#    define NINFER_SOURCE_DIR "."
#endif

std::string read_template_fixture(const char* path) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error(std::string("cannot open ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

const std::string& qwen4_35b_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tools/chat_templates/qwen4_35b.jinja");
    return source;
}

fi::ChatMessage chat_message(ninfer::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back({.kind = fi::ChatPartKind::Text, .text = std::move(content)});
    return message;
}

int check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const auto compiled        = fi::CompiledChatTemplate::resolve(qwen4_35b_template_source());
    const fi::ChatMessage user = chat_message(ninfer::ChatRole::User, "Hello");
    int failures               = 0;
    {
        // Default: the terse high-effort line and the unconditional `<think>` open.
        const auto rendered = compiled.render({user});
        failures += check(rendered.text == "<|im_start|>system\n"
                                           "Reasoning effort is set to high.<|im_end|>\n"
                                           "<|im_start|>user\n"
                                           "Hello<|im_end|>\n"
                                           "<|im_start|>assistant\n"
                                           "<think>",
                          "the Qwen4-35B template did not render its default effort prompt");
    }
    {
        // The protocol's explicit None disables thinking: 'off' closes the generation open.
        fi::ChatRenderOptions options;
        options.reasoning_effort = ninfer::ReasoningEffort::None;
        const auto rendered      = compiled.render({user}, options);
        failures += check(rendered.text == "<|im_start|>system\n"
                                           "Reasoning effort is set to off.<|im_end|>\n"
                                           "<|im_start|>user\n"
                                           "Hello<|im_end|>\n"
                                           "<|im_start|>assistant\n"
                                           "<think></think>",
                          "the Qwen4-35B off effort did not close the generation open");
    }
    {
        // Assistant history keeps the bare think tags; xhigh renders its own terse line.
        fi::ChatMessage assistant   = chat_message(ninfer::ChatRole::Assistant, "answer");
        assistant.reasoning_content = "why";
        fi::ChatRenderOptions options;
        options.reasoning_effort = ninfer::ReasoningEffort::XHigh;
        const auto rendered      = compiled.render({user, assistant}, options);
        failures += check(rendered.text == "<|im_start|>system\n"
                                           "Reasoning effort is set to xhigh.<|im_end|>\n"
                                           "<|im_start|>user\n"
                                           "Hello<|im_end|>\n"
                                           "<|im_start|>assistant\n"
                                           "<think>why</think>answer<|im_end|>\n"
                                           "<|im_start|>assistant\n"
                                           "<think>",
                          "the Qwen4-35B assistant history did not keep the bare think tags");
    }
    {
        // Tool results are their own `<|im_start|>tool` blocks, not grouped user turns.
        const auto rendered =
            compiled.render({user, chat_message(ninfer::ChatRole::Tool, "sunny")});
        failures +=
            check(rendered.text.find("<|im_start|>tool\nsunny\n<|im_end|>\n") != std::string::npos,
                  "the Qwen4-35B template did not render a standalone tool block");
    }
    {
        // A leading system message stays its own block after the effort preamble.
        const auto rendered =
            compiled.render({chat_message(ninfer::ChatRole::System, "be nice"), user});
        failures += check(rendered.text == "<|im_start|>system\n"
                                           "Reasoning effort is set to high.<|im_end|>\n"
                                           "<|im_start|>system\n"
                                           "be nice<|im_end|>\n"
                                           "<|im_start|>user\n"
                                           "Hello<|im_end|>\n"
                                           "<|im_start|>assistant\n"
                                           "<think>",
                          "the Qwen4-35B template did not keep the leading system block");
    }
    if (failures == 0) { std::cout << "OK chat template semantics\n"; }
    return failures == 0 ? 0 : 1;
}

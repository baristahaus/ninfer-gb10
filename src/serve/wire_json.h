#pragma once

// Shared JSON scaffolding and tool-lowering primitives for the serve wire adapters.
// Protocol adapters keep their own wire-visible error messages and envelope shapes.

#include "serve/request.h"
#include "serve/request_json.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer::serve {

void require_object(const RequestJson& value, std::string_view message,
                    std::string_view param = {});
std::string require_model(const RequestJson& body);

std::optional<int> optional_int(const RequestJson& object, const char* key);
std::optional<double> optional_number(const RequestJson& object, const char* key);
bool optional_bool(const RequestJson& object, const char* key, bool fallback);
[[nodiscard]] bool valid_tool_name(std::string_view name, std::size_t maximum_length) noexcept;

// Optional typed members: null/absent yields nullopt; a wrong type raises
// bad_request(message, param).
std::optional<bool> optional_bool_member(const RequestJson& object, const char* key,
                                         const char* param, std::string_view message);
std::optional<std::string> optional_string_member(const RequestJson& object, const char* key,
                                                  const char* param, std::string_view message);

// Tool lowering shared by the protocol adapters. `description` is the wire-visible field name
// ("function name", "tool name", ...); `code` applies only to the shape rejection.
std::string require_tool_name(const RequestJson& object, const char* param,
                              std::string_view description, std::size_t maximum_length,
                              std::string_view code = {});

RequestJson tool_parameters(const RequestJson& function);

bool optional_strict_flag(const RequestJson& object, std::string_view description,
                          const char* param);

std::optional<ToolChoiceMode> openai_tool_choice_mode(std::string_view value) noexcept;

} // namespace ninfer::serve

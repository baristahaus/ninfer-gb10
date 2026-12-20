#include "serve/wire_json.h"
#include "serve/request_validation.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ninfer::serve {

void require_object(const RequestJson& value, std::string_view message, std::string_view param) {
    if (!value.is_object()) { bad_request(std::string(message), std::string(param)); }
}

std::string require_model(const RequestJson& body) {
    if (!body.contains("model") || !body.at("model").is_string() ||
        body.at("model").get_ref<const std::string&>().empty()) {
        bad_request("missing required field: model", "model");
    }
    return body.at("model").get<std::string>();
}

std::optional<int> optional_int(const RequestJson& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    const RequestJson& value = object.at(key);
    if (!value.is_number_integer()) { bad_request(std::string(key) + " must be an integer", key); }
    if (value.is_number_unsigned()) {
        const std::uint64_t converted = value.get<std::uint64_t>();
        if (converted > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            bad_request(std::string(key) + " is out of range", key);
        }
        return static_cast<int>(converted);
    }
    const std::int64_t converted = value.get<std::int64_t>();
    if (converted < std::numeric_limits<int>::min() ||
        converted > std::numeric_limits<int>::max()) {
        bad_request(std::string(key) + " is out of range", key);
    }
    return static_cast<int>(converted);
}

std::optional<double> optional_number(const RequestJson& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_number()) { bad_request(std::string(key) + " must be a number", key); }
    const double value = object.at(key).get<double>();
    if (!std::isfinite(value)) { bad_request(std::string(key) + " must be finite", key); }
    return value;
}

bool optional_bool(const RequestJson& object, const char* key, bool fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    if (!object.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return object.at(key).get<bool>();
}

bool valid_tool_name(std::string_view name, std::size_t maximum_length) noexcept {
    if (name.empty() || name.size() > maximum_length) { return false; }
    for (const unsigned char character : name) {
        if (std::isalnum(character) == 0 && character != '_' && character != '-') { return false; }
    }
    return true;
}

std::optional<bool> optional_bool_member(const RequestJson& object, const char* key,
                                         const char* param, std::string_view message) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_boolean()) { bad_request(std::string(message), param); }
    return object.at(key).get<bool>();
}

std::optional<std::string> optional_string_member(const RequestJson& object, const char* key,
                                                  const char* param, std::string_view message) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_string()) { bad_request(std::string(message), param); }
    return object.at(key).get<std::string>();
}

std::string require_tool_name(const RequestJson& object, const char* param,
                              std::string_view description, std::size_t maximum_length,
                              std::string_view code) {
    if (!object.contains("name") || !object.at("name").is_string()) {
        bad_request(std::string(description) + " must be a string", param);
    }
    std::string name = object.at("name").get<std::string>();
    if (!valid_tool_name(name, maximum_length)) {
        bad_request(std::string(description) + " must match [A-Za-z0-9_-]{1," +
                        std::to_string(maximum_length) + "}",
                    param, std::string(code));
    }
    return name;
}

RequestJson tool_parameters(const RequestJson& function) {
    if (!function.contains("parameters") || function.at("parameters").is_null()) {
        return RequestJson{{"type", "object"}, {"properties", RequestJson::object()}};
    }
    if (!function.at("parameters").is_object()) {
        bad_request("function parameters must be a JSON object", "tools");
    }
    return function.at("parameters");
}

bool optional_strict_flag(const RequestJson& object, std::string_view description,
                          const char* param) {
    if (!object.contains("strict") || object.at("strict").is_null()) { return false; }
    if (!object.at("strict").is_boolean()) {
        bad_request(std::string(description) + " strict must be a boolean", param);
    }
    return object.at("strict").get<bool>();
}

std::optional<ToolChoiceMode> openai_tool_choice_mode(std::string_view value) noexcept {
    if (value == "auto") { return ToolChoiceMode::Auto; }
    if (value == "none") { return ToolChoiceMode::None; }
    if (value == "required") { return ToolChoiceMode::Required; }
    return std::nullopt;
}

} // namespace ninfer::serve

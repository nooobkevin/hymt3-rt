#pragma once
#include <string>
#include <vector>

namespace hymt3 {

struct ChatMessage {
    std::string role;
    std::string content;
};

static inline std::string format_chat_prompt(const std::vector<ChatMessage>& msgs, bool add_generation_prompt = true) {
    std::string out;
    size_t start = 0;
    out += "<｜hy_begin▁of▁sentence｜>";
    if (!msgs.empty() && msgs[0].role == "system") {
        out += msgs[0].content;
        out += "<｜hy_place▁holder▁no▁3｜>";
        start = 1;
    }
    for (size_t i = start; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") {
            out += "<｜hy_User｜>";
            out += msgs[i].content;
        } else if (msgs[i].role == "assistant") {
            out += "<｜hy_Assistant｜>";
            out += msgs[i].content;
            out += "<｜hy_place▁holder▁no▁2｜>";
        }
    }
    out += add_generation_prompt ? "<｜hy_Assistant｜>" : "<｜hy_place▁holder▁no▁8｜>";
    return out;
}

} // namespace hymt3

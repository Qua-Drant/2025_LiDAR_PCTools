#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace pctools {

inline void initConsoleUTF8() {
#ifdef _WIN32
    // 仅设置标准输出为 UTF-8，不调用 SetConsoleCP 以免破坏窄字符中文路径文件打开
    SetConsoleOutputCP(CP_UTF8);
#endif
}

inline std::string trimQuotesAndSpace(std::string s) {
    auto is_space = [](unsigned char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };
    while (!s.empty() && is_space(static_cast<unsigned char>(s.front()))) {
        s.erase(s.begin());
    }
    while (!s.empty() && is_space(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    if (s.size() >= 2 &&
        ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1, s.size() - 2);
        while (!s.empty() && is_space(static_cast<unsigned char>(s.front()))) {
            s.erase(s.begin());
        }
        while (!s.empty() && is_space(static_cast<unsigned char>(s.back()))) {
            s.pop_back();
        }
    }
    return s;
}

inline std::string toLowerASCII(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline bool hasExtensionCI(const std::string& path, const std::string& dot_ext) {
    std::string clean = trimQuotesAndSpace(path);
    std::string ext_low = toLowerASCII(dot_ext);
    if (clean.size() <= ext_low.size()) {
        return false;
    }
    return toLowerASCII(clean.substr(clean.size() - ext_low.size())) == ext_low;
}

inline std::string ensureTrailingSlash(std::string dir) {
    dir = trimQuotesAndSpace(dir);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
        dir.push_back('/');
    }
    return dir;
}

inline bool readInteractiveLine(const std::string& prompt, std::string& out) {
    if (!prompt.empty()) {
        std::cout << prompt << std::endl;
    }
    std::string raw;
    if (!std::getline(std::cin >> std::ws, raw)) {
        return false;
    }
    out = trimQuotesAndSpace(raw);
    return !out.empty();
}

inline void readOptionalInteractiveLine(const std::string& prompt, std::string& out) {
    if (!prompt.empty()) {
        std::cout << prompt << std::endl;
    }
    std::string raw;
    if (!std::getline(std::cin, raw)) {
        out.clear();
        return;
    }
    out = trimQuotesAndSpace(raw);
}

template <typename T>
inline bool parseNumber(const std::string& text, T& value) {
    std::string clean = trimQuotesAndSpace(text);
    if (clean.empty()) {
        return false;
    }
    std::istringstream iss(clean);
    T parsed{};
    char extra = '\0';
    if (!(iss >> parsed) || (iss >> extra)) {
        return false;
    }
    value = parsed;
    return true;
}

template <typename T>
inline bool readInteractiveNumber(const std::string& prompt, T& value) {
    std::string line;
    if (!readInteractiveLine(prompt, line)) {
        return false;
    }
    return parseNumber<T>(line, value);
}

inline bool readInteractiveYesNo(const std::string& prompt, bool& yes) {
    std::string line;
    if (!readInteractiveLine(prompt, line)) {
        yes = false;
        return true;
    }
    std::string low = toLowerASCII(line);
    if (low == "y" || low == "yes") {
        yes = true;
        return true;
    }
    if (low == "n" || low == "no") {
        yes = false;
        return true;
    }
    return false;
}

}  // namespace pctools

#include "psv/cli.hpp"
#include "psv/log.hpp"

#include <ctime>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifndef PSV_TOOLS_VERSION
#define PSV_TOOLS_VERSION "unknown"
#endif

namespace psv {

ArgParser::ArgParser(std::string program, std::string description)
    : program_(std::move(program))
    , description_(std::move(description)) {}

void ArgParser::addOption(const std::string& name, const std::string& help, const std::string& default_value,
                          bool required, bool multiple) {
    order_.push_back(name);
    specs_[name] = Spec{help, default_value, required, multiple, false};
}

void ArgParser::addFlag(const std::string& name, const std::string& help) {
    order_.push_back(name);
    specs_[name] = Spec{help, "", false, false, true};
}

void ArgParser::setEpilog(const std::string& text) {
    epilog_ = text;
}

std::string ArgParser::usage() const {
    std::ostringstream os;
    os << "usage: " << program_;
    for (const auto& name : order_) {
        const Spec& s = specs_.at(name);
        if (s.required)
            os << " --" << name << (s.multiple ? " <value>..." : " <value>");
    }
    os << " [options]\n\n" << description_ << "\n\noptions:\n";
    for (const auto& name : order_) {
        const Spec& s = specs_.at(name);
        std::string left = "  --" + name + (s.is_flag ? "" : (s.multiple ? " <value>..." : " <value>"));
        if (left.size() < 30)
            left += std::string(30 - left.size(), ' ');
        else
            left += "\n" + std::string(30, ' ');
        os << left << s.help;
        if (s.required)
            os << " (required)";
        else if (!s.default_value.empty())
            os << " (default: " << s.default_value << ")";
        os << "\n";
    }
    os << "  --help                      show this help\n";
    if (!epilog_.empty())
        os << "\n" << epilog_ << "\n";
    return os.str();
}

bool ArgParser::parse(int argc, char** argv, int& exit_code) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << usage();
            exit_code = 0;
            return false;
        }
        if (arg.rfind("--", 0) != 0 || !specs_.count(arg.substr(2))) {
            std::cerr << program_ << ": unknown argument '" << arg << "' (see --help)\n";
            exit_code = 2;
            return false;
        }
        const std::string name = arg.substr(2);
        const Spec& s = specs_.at(name);
        if (s.is_flag) {
            values_[name] = {"1"};
            continue;
        }
        std::vector<std::string> vals;
        while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
            vals.push_back(argv[++i]);
            if (!s.multiple)
                break;
        }
        if (vals.empty()) {
            std::cerr << program_ << ": --" << name << " needs a value\n";
            exit_code = 2;
            return false;
        }
        values_[name] = vals;
    }
    for (const auto& name : order_) {
        if (specs_.at(name).required && !values_.count(name)) {
            std::cerr << program_ << ": missing --" << name << " (see --help)\n";
            exit_code = 2;
            return false;
        }
    }
    return true;
}

bool ArgParser::has(const std::string& name) const {
    return values_.count(name) || !specs_.at(name).default_value.empty();
}

std::string ArgParser::get(const std::string& name) const {
    const auto it = values_.find(name);
    if (it != values_.end())
        return it->second.front();
    return specs_.at(name).default_value;
}

std::vector<std::string> ArgParser::getList(const std::string& name) const {
    const auto it = values_.find(name);
    if (it != values_.end())
        return it->second;
    const std::string d = specs_.at(name).default_value;
    return d.empty() ? std::vector<std::string>() : std::vector<std::string>{d};
}

bool ArgParser::flag(const std::string& name) const {
    return values_.count(name) > 0;
}

int ArgParser::getInt(const std::string& name) const {
    const std::string v = get(name);
    try {
        std::size_t used = 0;
        const int out = std::stoi(v, &used);
        if (used == v.size())
            return out;
    } catch (...) {
    }
    throw std::runtime_error("--" + name + " expects an integer, got '" + v + "'");
}

double ArgParser::getDouble(const std::string& name) const {
    const std::string v = get(name);
    try {
        std::size_t used = 0;
        const double out = std::stod(v, &used);
        if (used == v.size())
            return out;
    } catch (...) {
    }
    throw std::runtime_error("--" + name + " expects a number, got '" + v + "'");
}

std::string toolsVersion() {
    return PSV_TOOLS_VERSION;
}

std::string isoTimeNow() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
    return buf;
}

Log consoleLog() {
    Log log;
    log.info = [](const std::string& line) { std::cout << line << "\n" << std::flush; };
    log.warning = [](const std::string& line) { std::cerr << "warning: " << line << "\n"; };
    return log;
}

} // namespace psv

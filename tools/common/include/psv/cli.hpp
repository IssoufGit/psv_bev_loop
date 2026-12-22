// Minimal command-line parsing shared by the tools: "--name value", "--name v1 v2 ...",
// "--flag" and --help. Keeps the tools dependency-free.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace psv {

class ArgParser {
public:
    ArgParser(std::string program, std::string description);

    // An option taking one value (or several, if `multiple`). An empty default means "unset".
    void addOption(const std::string& name, const std::string& help, const std::string& default_value = "",
                   bool required = false, bool multiple = false);
    void addFlag(const std::string& name, const std::string& help);
    // Extra text printed at the end of --help (examples, notes).
    void setEpilog(const std::string& text);

    // Returns false if the program should exit: after --help (exit_code 0) or on an error
    // (message printed, exit_code 2).
    bool parse(int argc, char** argv, int& exit_code);

    bool has(const std::string& name) const;
    std::string get(const std::string& name) const;
    std::vector<std::string> getList(const std::string& name) const;
    bool flag(const std::string& name) const;
    int getInt(const std::string& name) const;
    double getDouble(const std::string& name) const;

    std::string usage() const;

private:
    struct Spec {
        std::string help;
        std::string default_value;
        bool required = false;
        bool multiple = false;
        bool is_flag = false;
    };
    std::string program_;
    std::string description_;
    std::string epilog_;
    std::vector<std::string> order_;
    std::map<std::string, Spec> specs_;
    std::map<std::string, std::vector<std::string>> values_;
};

// Version string of the build (git commit at configure time), for output metadata.
std::string toolsVersion();

// Current local time as "2025-03-18T13:02:14".
std::string isoTimeNow();

} // namespace psv
